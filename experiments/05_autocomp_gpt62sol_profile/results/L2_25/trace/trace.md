# Optimization trace: Prob(kb-level2, 25)

Run: `/Users/omagr/Documents/Personal/SysML/kernel_gen_project/experiments/05_autocomp_gpt62sol_profile/results/L2_25`

| | |
|---|---|
| Search | 8 rounds finished (2 translate + 6 optimize), beam 4, 4 plans per kernel |
| Kernels generated | 108 (96 correct real CUDA, 0 correct but PyTorch only) |
| Reference | eager -, torch.compile - (median over this run's evals) |
| Best real-CUDA kernel | 8.15: 2.76 ms, **6.99x eager**, - torch.compile |
| Wall-clock | 102 min |

## Best kernel's path

Each step applies one plan to its parent. *Technique* is what the agent's plan says it applies (not verified). Speedups are latency ratios vs the starting code's latency in this run.

| Step | Kernel | Round | Technique (agent's claim) | Plan says | Latency | vs parent | vs reference |
|---|---|---|---|---|---|---|---|
| 0 | 0 | start | - | PyTorch reference | 19.30 ms | - | 1.00x |
| 1 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | Phase 1 plan: replace the post-convolution operations with one inline CUDA kernel. Keep the cuDNN convolution in FP32... | 16.30 ms | 1.18x | 1.18x |
| 2 | 2.2 | translate | translate to CUDA | replace the forward F.conv2d call with an inline CUDA convolution. The profile puts 92% of GPU time in the convolutio... | 6.72 ms | 2.43x | 2.87x |
| 3 | 3.7 | optimize | Cache redundantly computed data in shared memory | Phase 3/8 — Optimization 3: Cache overlapping input rows in shared memory | 5.65 ms | 1.19x | 3.42x |
| 4 | 4.2 | optimize | Reuse intermediate results where possible (e.g. shared activations) | Select optimization 7: reuse intermediate results. Change tensorconv so each warp loads a packed filter fragment once... | 5.30 ms | 1.07x | 3.64x |
| 5 | 5.3 | optimize | Loop unrolling (#pragma unroll) | Phase 5 plan: apply optimization 3, loop unrolling, to the Tensor Core kernel’s K loop. | 5.17 ms | 1.03x | 3.73x |
| 6 | 6.5 | optimize | (unlabeled) | The dominant cost is the 18 TF32 K-steps per output tile, not filter packing. The original kernel uses three m16n8k8 ... | 3.22 ms | 1.61x | 5.99x |
| 7 | 8.15 | optimize | (unlabeled) | I would change where the kernel spends precision. The current kernel computes the high product and both residual cros... | 2.76 ms | 1.17x | 6.99x |

## Every kernel

`kept` = selected for the beam (a parent for the next round).

| Kernel | Parent | Round | Technique (agent's claim) | Outcome | Latency | vs parent | kept |
|---|---|---|---|---|---|---|---|
| 0 | - | start | - | start (PyTorch reference) | 19.30 ms | - | yes |
| 1.0 | 0 | translate | translate to CUDA | wrong output or runtime error | - | - |  |
| 1.1 | 0 | translate | Convert a PyTorch operation to inline CUDA C++ code | build / load failed | - | - |  |
| 1.2 | 0 | translate | translate to CUDA | build / load failed | - | - |  |
| 1.3 | 0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 16.30 ms | 1.18x | yes |
| 2.0 | 1.3 | translate | translate to CUDA | correct (real CUDA) | 6.50 ms | 2.51x | yes |
| 2.1 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | build / load failed | - | - |  |
| 2.2 | 1.3 | translate | translate to CUDA | correct (real CUDA) | 6.72 ms | 2.43x | yes |
| 2.3 | 1.3 | translate | translate to CUDA | correct (real CUDA) | 11.20 ms | 1.46x | yes |
| 2.4 | 0 | translate | translate to CUDA | build / load failed | - | - |  |
| 2.5 | 0 | translate | translate to CUDA | wrong output or runtime error | - | - |  |
| 2.6 | 0 | translate | translate to CUDA | build / load failed | - | - |  |
| 2.7 | 0 | translate | translate to CUDA | correct (real CUDA) | 16.20 ms | 1.19x | yes |
| 3.0 | 2.0 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 6.22 ms | 1.05x | yes |
| 3.1 | 2.0 | optimize | Minimize number of synchronization points | correct (real CUDA) | 6.51 ms | 1.00x |  |
| 3.2 | 2.0 | optimize | Use CUDA warp-level primitives for synchronization | correct (real CUDA) | 9.52 ms | 0.68x |  |
| 3.3 | 2.0 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 6.12 ms | 1.06x | yes |
| 3.4 | 2.2 | optimize | (unlabeled) | correct (real CUDA) | 6.87 ms | 0.98x |  |
| 3.5 | 2.2 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 6.44 ms | 1.04x |  |
| 3.6 | 2.2 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 5.70 ms | 1.18x | yes |
| 3.7 | 2.2 | optimize | Cache redundantly computed data in shared memory | correct (real CUDA) | 5.65 ms | 1.19x | yes |
| 3.8 | 2.3 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 6.65 ms | 1.68x |  |
| 3.9 | 2.3 | optimize | Cache redundantly computed data in shared memory | correct (real CUDA) | 6.90 ms | 1.62x |  |
| 3.10 | 2.3 | optimize | Cache redundantly computed data in shared memory | correct (real CUDA) | 6.85 ms | 1.64x |  |
| 3.11 | 2.3 | optimize | Cache redundantly computed data in shared memory | correct (real CUDA) | 8.95 ms | 1.25x |  |
| 3.12 | 2.7 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | static check: other | - | - |  |
| 3.13 | 2.7 | optimize | Ensure data is stored in contiguous memory blocks | wrong output or runtime error | - | - |  |
| 3.14 | 2.7 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | static check: other | - | - |  |
| 3.15 | 2.7 | optimize | Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8) | wrong output or runtime error | - | - |  |
| 4.0 | 3.7 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 6.86 ms | 0.82x |  |
| 4.1 | 3.7 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 6.20 ms | 0.91x |  |
| 4.2 | 3.7 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 5.30 ms | 1.07x | yes |
| 4.3 | 3.7 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 6.48 ms | 0.87x |  |
| 4.4 | 3.6 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 6.09 ms | 0.94x |  |
| 4.5 | 3.6 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 7.30 ms | 0.78x |  |
| 4.6 | 3.6 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 6.93 ms | 0.82x |  |
| 4.7 | 3.6 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 5.91 ms | 0.96x |  |
| 4.8 | 3.3 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 6.42 ms | 0.95x |  |
| 4.9 | 3.3 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 7.02 ms | 0.87x |  |
| 4.10 | 3.3 | optimize | Minimize data movement | correct (real CUDA) | 9.12 ms | 0.67x |  |
| 4.11 | 3.3 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 7.52 ms | 0.81x |  |
| 4.12 | 3.0 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 5.36 ms | 1.16x | yes |
| 4.13 | 3.0 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 6.11 ms | 1.02x |  |
| 4.14 | 3.0 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 6.00 ms | 1.04x |  |
| 4.15 | 3.0 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 5.85 ms | 1.06x |  |
| 5.0 | 4.2 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 7.12 ms | 0.74x |  |
| 5.1 | 4.2 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 6.32 ms | 0.84x |  |
| 5.2 | 4.2 | optimize | Loop unrolling (#pragma unroll) | correct (real CUDA) | 5.13 ms | 1.03x | yes |
| 5.3 | 4.2 | optimize | Loop unrolling (#pragma unroll) | correct (real CUDA) | 5.17 ms | 1.03x | yes |
| 5.4 | 4.12 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 5.60 ms | 0.96x |  |
| 5.5 | 4.12 | optimize | Use CUDA warp-level primitives for synchronization | correct (real CUDA) | 5.86 ms | 0.91x |  |
| 5.6 | 4.12 | optimize | Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | correct (real CUDA) | 5.47 ms | 0.98x |  |
| 5.7 | 4.12 | optimize | Substitute operations with equivalent operations that are faster | static check: other | - | - |  |
| 5.8 | 3.7 | optimize | Loop unrolling (#pragma unroll) | correct (real CUDA) | 6.29 ms | 0.90x |  |
| 5.9 | 3.7 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 8.48 ms | 0.67x |  |
| 5.10 | 3.7 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 6.51 ms | 0.87x |  |
| 5.11 | 3.7 | optimize | (unlabeled) | correct (real CUDA) | 5.20 ms | 1.09x | yes |
| 5.12 | 3.6 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 6.36 ms | 0.90x |  |
| 5.13 | 3.6 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 6.57 ms | 0.87x |  |
| 5.14 | 3.6 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 6.18 ms | 0.92x |  |
| 5.15 | 3.6 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 6.08 ms | 0.94x |  |
| 6.0 | 5.2 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 7.21 ms | 0.71x |  |
| 6.1 | 5.2 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 5.73 ms | 0.90x |  |
| 6.2 | 5.2 | optimize | Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations | correct (real CUDA) | 6.44 ms | 0.80x |  |
| 6.3 | 5.2 | optimize | (unlabeled) | correct (real CUDA) | 3.25 ms | 1.58x | yes |
| 6.4 | 5.3 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 7.85 ms | 0.66x |  |
| 6.5 | 5.3 | optimize | (unlabeled) | correct (real CUDA) | 3.22 ms | 1.61x | yes |
| 6.6 | 5.3 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 4.77 ms | 1.08x | yes |
| 6.7 | 5.3 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 6.35 ms | 0.81x |  |
| 6.8 | 5.11 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 5.52 ms | 0.94x |  |
| 6.9 | 5.11 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 4.89 ms | 1.06x | yes |
| 6.10 | 5.11 | optimize | Use registers efficiently; avoid register spilling | correct (real CUDA) | 4.95 ms | 1.05x |  |
| 6.11 | 5.11 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 4.92 ms | 1.06x |  |
| 6.12 | 4.2 | optimize | Merge low-level operations | correct (real CUDA) | 7.13 ms | 0.74x |  |
| 6.13 | 4.2 | optimize | Classical compiler optimizations | correct (real CUDA) | 4.99 ms | 1.06x |  |
| 6.14 | 4.2 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 7.12 ms | 0.74x |  |
| 6.15 | 4.2 | optimize | Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | correct (real CUDA) | 6.67 ms | 0.79x |  |
| 7.0 | 6.5 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 3.18 ms | 1.01x | yes |
| 7.1 | 6.5 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 3.07 ms | 1.05x | yes |
| 7.2 | 6.5 | optimize | Reorder operations or blocks of operations | correct (real CUDA) | 3.13 ms | 1.03x | yes |
| 7.3 | 6.5 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 3.38 ms | 0.95x |  |
| 7.4 | 6.3 | optimize | Use registers efficiently; avoid register spilling | correct (real CUDA) | 4.20 ms | 0.77x |  |
| 7.5 | 6.3 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 3.67 ms | 0.89x |  |
| 7.6 | 6.3 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 3.69 ms | 0.88x |  |
| 7.7 | 6.3 | optimize | Use cuBLASLt for Tensor Core GEMM operations | correct (real CUDA) | 16.60 ms | 0.20x |  |
| 7.8 | 6.6 | optimize | Use registers efficiently; avoid register spilling | correct (real CUDA) | 5.13 ms | 0.93x |  |
| 7.9 | 6.6 | optimize | Use registers efficiently; avoid register spilling | correct (real CUDA) | 8.29 ms | 0.58x |  |
| 7.10 | 6.6 | optimize | Any other optimizations that you think are relevant | correct (real CUDA) | 4.73 ms | 1.01x |  |
| 7.11 | 6.6 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 7.91 ms | 0.60x |  |
| 7.12 | 6.9 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 5.14 ms | 0.95x |  |
| 7.13 | 6.9 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 4.97 ms | 0.98x |  |
| 7.14 | 6.9 | optimize | Substitute operations with equivalent operations that are faster | correct (real CUDA) | 3.61 ms | 1.35x |  |
| 7.15 | 6.9 | optimize | (unlabeled) | correct (real CUDA) | 4.76 ms | 1.03x |  |
| 8.0 | 7.1 | optimize | (unlabeled) | correct (real CUDA) | 2.87 ms | 1.07x | yes |
| 8.1 | 7.1 | optimize | Convert an operation to optimized CUDA C++ code | correct (real CUDA) | 3.13 ms | 0.98x |  |
| 8.2 | 7.1 | optimize | Reorder operations or blocks of operations | correct (real CUDA) | 3.21 ms | 0.96x |  |
| 8.3 | 7.1 | optimize | Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | correct (real CUDA) | 3.82 ms | 0.80x |  |
| 8.4 | 7.2 | optimize | Tile operations for optimal cache utilization | correct (real CUDA) | 3.00 ms | 1.04x |  |
| 8.5 | 7.2 | optimize | Any other optimizations that you think are relevant | correct (real CUDA) | 3.70 ms | 0.85x |  |
| 8.6 | 7.2 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 10.80 ms | 0.29x |  |
| 8.7 | 7.2 | optimize | Ensure data is stored in contiguous memory blocks | correct (real CUDA) | 3.67 ms | 0.85x |  |
| 8.8 | 7.0 | optimize | Maximize occupancy without excessive register usage | correct (real CUDA) | 3.38 ms | 0.94x |  |
| 8.9 | 7.0 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 3.02 ms | 1.05x |  |
| 8.10 | 7.0 | optimize | Use registers efficiently; avoid register spilling | correct (real CUDA) | 3.33 ms | 0.95x |  |
| 8.11 | 7.0 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 3.06 ms | 1.04x |  |
| 8.12 | 6.5 | optimize | Convert an operation to optimized CUDA C++ code | correct (real CUDA) | 3.19 ms | 1.01x |  |
| 8.13 | 6.5 | optimize | Reuse intermediate results where possible (e.g. shared activations) | correct (real CUDA) | 2.93 ms | 1.10x | yes |
| 8.14 | 6.5 | optimize | Vectorize operations by using wider data types | correct (real CUDA) | 2.91 ms | 1.11x | yes |
| 8.15 | 6.5 | optimize | (unlabeled) | correct (real CUDA) | 2.76 ms | 1.17x | yes |

## Techniques tried

Per menu item the agent claimed. *Faster* = correct real-CUDA kernel >2% faster than its parent.

| Technique (agent's claim) | Tried | Correct | Faster than parent | Best gain over parent |
|---|---|---|---|---|
| Reuse intermediate results where possible (e.g. shared activations) | 10 | 10 | 8 | 1.68x |
| (unlabeled) | 7 | 7 | 6 | 1.61x |
| translate to CUDA | 9 | 4 | 4 | 2.51x |
| Cache redundantly computed data in shared memory | 4 | 4 | 4 | 1.64x |
| Vectorize operations by using wider data types | 14 | 14 | 3 | 1.11x |
| Maximize occupancy without excessive register usage | 12 | 12 | 3 | 1.06x |
| Tile operations for optimal cache utilization | 7 | 7 | 2 | 1.06x |
| Loop unrolling (#pragma unroll) | 3 | 3 | 2 | 1.03x |
| Arrange data access patterns to maximize memory bandwidth and minimize latency through techniques like shared memory usage, coalesced global memory access, and memory padding | 9 | 9 | 1 | 1.08x |
| Choose optimal convolution algorithms (FFT, Winograd, implicit GEMM) based on kernel size | 5 | 3 | 1 | 1.05x |
| Use registers efficiently; avoid register spilling | 5 | 5 | 1 | 1.05x |
| Convert a PyTorch operation to inline CUDA C++ code | 3 | 1 | 1 | 1.18x |
| Substitute operations with equivalent operations that are faster | 2 | 1 | 1 | 1.35x |
| Reorder operations or blocks of operations | 2 | 2 | 1 | 1.03x |
| Classical compiler optimizations | 1 | 1 | 1 | 1.06x |
| Use CUDA warp-level primitives for synchronization | 2 | 2 | 0 | 0.91x |
| Ensure data is stored in contiguous memory blocks | 2 | 1 | 0 | 0.85x |
| Any other optimizations that you think are relevant | 2 | 2 | 0 | 1.01x |
| Convert an operation to optimized CUDA C++ code | 2 | 2 | 0 | 1.01x |
| Minimize number of synchronization points | 1 | 1 | 0 | 1.00x |
| Use Tensor Cores (e.g. wmma APIs) for mixed precision acceleration (FP16, TF32, INT8) | 1 | 0 | 0 | - |
| Minimize data movement | 1 | 1 | 0 | 0.67x |
| Reduce the number of passes over global memory by restructuring the algorithm (e.g. compute several reductions in one pass with an online/streaming formulation) | 1 | 1 | 0 | 0.98x |
| Memory Coalescing: optimize CUDA kernel performance by ensuring threads in the same warp access contiguous memory locations | 1 | 1 | 0 | 0.80x |
| Merge low-level operations | 1 | 1 | 0 | 0.74x |
| Use cuBLASLt for Tensor Core GEMM operations | 1 | 1 | 0 | 0.20x |

## Search tree

Bold border: best kernel's path. Green: correct real CUDA. Red: failed. Grey: correct but PyTorch only.

```mermaid
flowchart LR
  n0["0<br/>start<br/>19.3 ms"]
  n1_0["1.0<br/>translate to CUDA<br/>x"]
  n0 --> n1_0
  n1_1["1.1<br/>Convert a PyTorch operation to inline <br/>x"]
  n0 --> n1_1
  n1_2["1.2<br/>translate to CUDA<br/>x"]
  n0 --> n1_2
  n1_3["1.3<br/>Convert a PyTorch operation to inline <br/>16.3 ms"]
  n0 --> n1_3
  n2_0["2.0<br/>translate to CUDA<br/>6.5 ms"]
  n1_3 --> n2_0
  n2_1["2.1<br/>Convert a PyTorch operation to inline <br/>x"]
  n1_3 --> n2_1
  n2_2["2.2<br/>translate to CUDA<br/>6.7 ms"]
  n1_3 --> n2_2
  n2_3["2.3<br/>translate to CUDA<br/>11.2 ms"]
  n1_3 --> n2_3
  n2_4["2.4<br/>translate to CUDA<br/>x"]
  n0 --> n2_4
  n2_5["2.5<br/>translate to CUDA<br/>x"]
  n0 --> n2_5
  n2_6["2.6<br/>translate to CUDA<br/>x"]
  n0 --> n2_6
  n2_7["2.7<br/>translate to CUDA<br/>16.2 ms"]
  n0 --> n2_7
  n3_0["3.0<br/>Choose optimal convolution algorithms <br/>6.2 ms"]
  n2_0 --> n3_0
  n3_1["3.1<br/>Minimize number of synchronization poi<br/>6.5 ms"]
  n2_0 --> n3_1
  n3_2["3.2<br/>Use CUDA warp-level primitives for syn<br/>9.5 ms"]
  n2_0 --> n3_2
  n3_3["3.3<br/>Reuse intermediate results where possi<br/>6.1 ms"]
  n2_0 --> n3_3
  n3_4["3.4<br/>?<br/>6.9 ms"]
  n2_2 --> n3_4
  n3_5["3.5<br/>Reuse intermediate results where possi<br/>6.4 ms"]
  n2_2 --> n3_5
  n3_6["3.6<br/>Reuse intermediate results where possi<br/>5.7 ms"]
  n2_2 --> n3_6
  n3_7["3.7<br/>Cache redundantly computed data in sha<br/>5.7 ms"]
  n2_2 --> n3_7
  n3_8["3.8<br/>Reuse intermediate results where possi<br/>6.7 ms"]
  n2_3 --> n3_8
  n3_9["3.9<br/>Cache redundantly computed data in sha<br/>6.9 ms"]
  n2_3 --> n3_9
  n3_10["3.10<br/>Cache redundantly computed data in sha<br/>6.8 ms"]
  n2_3 --> n3_10
  n3_11["3.11<br/>Cache redundantly computed data in sha<br/>8.9 ms"]
  n2_3 --> n3_11
  n3_12["3.12<br/>Choose optimal convolution algorithms <br/>x"]
  n2_7 --> n3_12
  n3_13["3.13<br/>Ensure data is stored in contiguous me<br/>x"]
  n2_7 --> n3_13
  n3_14["3.14<br/>Choose optimal convolution algorithms <br/>x"]
  n2_7 --> n3_14
  n3_15["3.15<br/>Use Tensor Cores e.g. wmma APIs for mi<br/>x"]
  n2_7 --> n3_15
  n4_0["4.0<br/>Vectorize operations by using wider da<br/>6.9 ms"]
  n3_7 --> n4_0
  n4_1["4.1<br/>Arrange data access patterns to maximi<br/>6.2 ms"]
  n3_7 --> n4_1
  n4_2["4.2<br/>Reuse intermediate results where possi<br/>5.3 ms"]
  n3_7 --> n4_2
  n4_3["4.3<br/>Vectorize operations by using wider da<br/>6.5 ms"]
  n3_7 --> n4_3
  n4_4["4.4<br/>Tile operations for optimal cache util<br/>6.1 ms"]
  n3_6 --> n4_4
  n4_5["4.5<br/>Arrange data access patterns to maximi<br/>7.3 ms"]
  n3_6 --> n4_5
  n4_6["4.6<br/>Tile operations for optimal cache util<br/>6.9 ms"]
  n3_6 --> n4_6
  n4_7["4.7<br/>Reuse intermediate results where possi<br/>5.9 ms"]
  n3_6 --> n4_7
  n4_8["4.8<br/>Arrange data access patterns to maximi<br/>6.4 ms"]
  n3_3 --> n4_8
  n4_9["4.9<br/>Tile operations for optimal cache util<br/>7.0 ms"]
  n3_3 --> n4_9
  n4_10["4.10<br/>Minimize data movement<br/>9.1 ms"]
  n3_3 --> n4_10
  n4_11["4.11<br/>Maximize occupancy without excessive r<br/>7.5 ms"]
  n3_3 --> n4_11
  n4_12["4.12<br/>Reuse intermediate results where possi<br/>5.4 ms"]
  n3_0 --> n4_12
  n4_13["4.13<br/>Vectorize operations by using wider da<br/>6.1 ms"]
  n3_0 --> n4_13
  n4_14["4.14<br/>Vectorize operations by using wider da<br/>6.0 ms"]
  n3_0 --> n4_14
  n4_15["4.15<br/>Tile operations for optimal cache util<br/>5.8 ms"]
  n3_0 --> n4_15
  n5_0["5.0<br/>Vectorize operations by using wider da<br/>7.1 ms"]
  n4_2 --> n5_0
  n5_1["5.1<br/>Vectorize operations by using wider da<br/>6.3 ms"]
  n4_2 --> n5_1
  n5_2["5.2<br/>Loop unrolling pragma unroll<br/>5.1 ms"]
  n4_2 --> n5_2
  n5_3["5.3<br/>Loop unrolling pragma unroll<br/>5.2 ms"]
  n4_2 --> n5_3
  n5_4["5.4<br/>Maximize occupancy without excessive r<br/>5.6 ms"]
  n4_12 --> n5_4
  n5_5["5.5<br/>Use CUDA warp-level primitives for syn<br/>5.9 ms"]
  n4_12 --> n5_5
  n5_6["5.6<br/>Reduce the number of passes over globa<br/>5.5 ms"]
  n4_12 --> n5_6
  n5_7["5.7<br/>Substitute operations with equivalent <br/>x"]
  n4_12 --> n5_7
  n5_8["5.8<br/>Loop unrolling pragma unroll<br/>6.3 ms"]
  n3_7 --> n5_8
  n5_9["5.9<br/>Vectorize operations by using wider da<br/>8.5 ms"]
  n3_7 --> n5_9
  n5_10["5.10<br/>Choose optimal convolution algorithms <br/>6.5 ms"]
  n3_7 --> n5_10
  n5_11["5.11<br/>?<br/>5.2 ms"]
  n3_7 --> n5_11
  n5_12["5.12<br/>Vectorize operations by using wider da<br/>6.4 ms"]
  n3_6 --> n5_12
  n5_13["5.13<br/>Maximize occupancy without excessive r<br/>6.6 ms"]
  n3_6 --> n5_13
  n5_14["5.14<br/>Maximize occupancy without excessive r<br/>6.2 ms"]
  n3_6 --> n5_14
  n5_15["5.15<br/>Maximize occupancy without excessive r<br/>6.1 ms"]
  n3_6 --> n5_15
  n6_0["6.0<br/>Arrange data access patterns to maximi<br/>7.2 ms"]
  n5_2 --> n6_0
  n6_1["6.1<br/>Maximize occupancy without excessive r<br/>5.7 ms"]
  n5_2 --> n6_1
  n6_2["6.2<br/>Memory Coalescing: optimize CUDA kerne<br/>6.4 ms"]
  n5_2 --> n6_2
  n6_3["6.3<br/>?<br/>3.2 ms"]
  n5_2 --> n6_3
  n6_4["6.4<br/>Arrange data access patterns to maximi<br/>7.8 ms"]
  n5_3 --> n6_4
  n6_5["6.5<br/>?<br/>3.2 ms"]
  n5_3 --> n6_5
  n6_6["6.6<br/>Arrange data access patterns to maximi<br/>4.8 ms"]
  n5_3 --> n6_6
  n6_7["6.7<br/>Arrange data access patterns to maximi<br/>6.3 ms"]
  n5_3 --> n6_7
  n6_8["6.8<br/>Reuse intermediate results where possi<br/>5.5 ms"]
  n5_11 --> n6_8
  n6_9["6.9<br/>Maximize occupancy without excessive r<br/>4.9 ms"]
  n5_11 --> n6_9
  n6_10["6.10<br/>Use registers efficiently avoid regist<br/>5.0 ms"]
  n5_11 --> n6_10
  n6_11["6.11<br/>Maximize occupancy without excessive r<br/>4.9 ms"]
  n5_11 --> n6_11
  n6_12["6.12<br/>Merge low-level operations<br/>7.1 ms"]
  n4_2 --> n6_12
  n6_13["6.13<br/>Classical compiler optimizations<br/>5.0 ms"]
  n4_2 --> n6_13
  n6_14["6.14<br/>Vectorize operations by using wider da<br/>7.1 ms"]
  n4_2 --> n6_14
  n6_15["6.15<br/>Choose optimal convolution algorithms <br/>6.7 ms"]
  n4_2 --> n6_15
  n7_0["7.0<br/>Arrange data access patterns to maximi<br/>3.2 ms"]
  n6_5 --> n7_0
  n7_1["7.1<br/>Maximize occupancy without excessive r<br/>3.1 ms"]
  n6_5 --> n7_1
  n7_2["7.2<br/>Reorder operations or blocks of operat<br/>3.1 ms"]
  n6_5 --> n7_2
  n7_3["7.3<br/>Vectorize operations by using wider da<br/>3.4 ms"]
  n6_5 --> n7_3
  n7_4["7.4<br/>Use registers efficiently avoid regist<br/>4.2 ms"]
  n6_3 --> n7_4
  n7_5["7.5<br/>Vectorize operations by using wider da<br/>3.7 ms"]
  n6_3 --> n7_5
  n7_6["7.6<br/>Vectorize operations by using wider da<br/>3.7 ms"]
  n6_3 --> n7_6
  n7_7["7.7<br/>Use cuBLASLt for Tensor Core GEMM oper<br/>16.6 ms"]
  n6_3 --> n7_7
  n7_8["7.8<br/>Use registers efficiently avoid regist<br/>5.1 ms"]
  n6_6 --> n7_8
  n7_9["7.9<br/>Use registers efficiently avoid regist<br/>8.3 ms"]
  n6_6 --> n7_9
  n7_10["7.10<br/>Any other optimizations that you think<br/>4.7 ms"]
  n6_6 --> n7_10
  n7_11["7.11<br/>Maximize occupancy without excessive r<br/>7.9 ms"]
  n6_6 --> n7_11
  n7_12["7.12<br/>Tile operations for optimal cache util<br/>5.1 ms"]
  n6_9 --> n7_12
  n7_13["7.13<br/>Tile operations for optimal cache util<br/>5.0 ms"]
  n6_9 --> n7_13
  n7_14["7.14<br/>Substitute operations with equivalent <br/>3.6 ms"]
  n6_9 --> n7_14
  n7_15["7.15<br/>?<br/>4.8 ms"]
  n6_9 --> n7_15
  n8_0["8.0<br/>?<br/>2.9 ms"]
  n7_1 --> n8_0
  n8_1["8.1<br/>Convert an operation to optimized CUDA<br/>3.1 ms"]
  n7_1 --> n8_1
  n8_2["8.2<br/>Reorder operations or blocks of operat<br/>3.2 ms"]
  n7_1 --> n8_2
  n8_3["8.3<br/>Arrange data access patterns to maximi<br/>3.8 ms"]
  n7_1 --> n8_3
  n8_4["8.4<br/>Tile operations for optimal cache util<br/>3.0 ms"]
  n7_2 --> n8_4
  n8_5["8.5<br/>Any other optimizations that you think<br/>3.7 ms"]
  n7_2 --> n8_5
  n8_6["8.6<br/>Maximize occupancy without excessive r<br/>10.8 ms"]
  n7_2 --> n8_6
  n8_7["8.7<br/>Ensure data is stored in contiguous me<br/>3.7 ms"]
  n7_2 --> n8_7
  n8_8["8.8<br/>Maximize occupancy without excessive r<br/>3.4 ms"]
  n7_0 --> n8_8
  n8_9["8.9<br/>Reuse intermediate results where possi<br/>3.0 ms"]
  n7_0 --> n8_9
  n8_10["8.10<br/>Use registers efficiently avoid regist<br/>3.3 ms"]
  n7_0 --> n8_10
  n8_11["8.11<br/>Vectorize operations by using wider da<br/>3.1 ms"]
  n7_0 --> n8_11
  n8_12["8.12<br/>Convert an operation to optimized CUDA<br/>3.2 ms"]
  n6_5 --> n8_12
  n8_13["8.13<br/>Reuse intermediate results where possi<br/>2.9 ms"]
  n6_5 --> n8_13
  n8_14["8.14<br/>Vectorize operations by using wider da<br/>2.9 ms"]
  n6_5 --> n8_14
  n8_15["8.15<br/>?<br/>2.8 ms"]
  n6_5 --> n8_15
  classDef ok fill:#d4edda,stroke:#2e7d32
  classDef bad fill:#f8d7da,stroke:#c62828
  classDef py fill:#e9ecef,stroke:#6c757d
  classDef path stroke-width:4px
  class n0 ok
  class n1_0 bad
  class n1_1 bad
  class n1_2 bad
  class n1_3 ok
  class n2_0 ok
  class n2_1 bad
  class n2_2 ok
  class n2_3 ok
  class n2_4 bad
  class n2_5 bad
  class n2_6 bad
  class n2_7 ok
  class n3_0 ok
  class n3_1 ok
  class n3_2 ok
  class n3_3 ok
  class n3_4 ok
  class n3_5 ok
  class n3_6 ok
  class n3_7 ok
  class n3_8 ok
  class n3_9 ok
  class n3_10 ok
  class n3_11 ok
  class n3_12 bad
  class n3_13 bad
  class n3_14 bad
  class n3_15 bad
  class n4_0 ok
  class n4_1 ok
  class n4_2 ok
  class n4_3 ok
  class n4_4 ok
  class n4_5 ok
  class n4_6 ok
  class n4_7 ok
  class n4_8 ok
  class n4_9 ok
  class n4_10 ok
  class n4_11 ok
  class n4_12 ok
  class n4_13 ok
  class n4_14 ok
  class n4_15 ok
  class n5_0 ok
  class n5_1 ok
  class n5_2 ok
  class n5_3 ok
  class n5_4 ok
  class n5_5 ok
  class n5_6 ok
  class n5_7 bad
  class n5_8 ok
  class n5_9 ok
  class n5_10 ok
  class n5_11 ok
  class n5_12 ok
  class n5_13 ok
  class n5_14 ok
  class n5_15 ok
  class n6_0 ok
  class n6_1 ok
  class n6_2 ok
  class n6_3 ok
  class n6_4 ok
  class n6_5 ok
  class n6_6 ok
  class n6_7 ok
  class n6_8 ok
  class n6_9 ok
  class n6_10 ok
  class n6_11 ok
  class n6_12 ok
  class n6_13 ok
  class n6_14 ok
  class n6_15 ok
  class n7_0 ok
  class n7_1 ok
  class n7_2 ok
  class n7_3 ok
  class n7_4 ok
  class n7_5 ok
  class n7_6 ok
  class n7_7 ok
  class n7_8 ok
  class n7_9 ok
  class n7_10 ok
  class n7_11 ok
  class n7_12 ok
  class n7_13 ok
  class n7_14 ok
  class n7_15 ok
  class n8_0 ok
  class n8_1 ok
  class n8_2 ok
  class n8_3 ok
  class n8_4 ok
  class n8_5 ok
  class n8_6 ok
  class n8_7 ok
  class n8_8 ok
  class n8_9 ok
  class n8_10 ok
  class n8_11 ok
  class n8_12 ok
  class n8_13 ok
  class n8_14 ok
  class n8_15 ok
  class n0,n1_3,n2_2,n3_7,n4_2,n5_3,n6_5,n8_15 path
```

## Step details

### Step 1: 0 -> 1.3, Convert a PyTorch operation to inline CUDA C++ code (1.18x vs parent)

Code change: +268 / -21 lines ([step_1.diff](step_1.diff)). The agent's plan (before its code):

> **Phase 1 plan: replace the post-convolution operations with one inline CUDA kernel.** Keep the cuDNN convolution in FP32, but call `F.conv2d` with `bias=None`. Pass its output and `self.conv.bias` to the custom kernel, which applies the bias, reduces across channels, and evaluates both `tanh` operations. Keep `self.conv` as the parameter holder so initialization and state-dict keys stay unchanged.
> 
> The convolution produces a `[128, 64, 254, 254]` tensor containing **2.11 GB** of FP32 values. The standalone bias addition reads and writes that entire tensor—about **4.23 GB** of traffic—before the minimum reduction reads it again. Applying bias as each value is loaded for the reduction eliminates that full-tensor pass.
> 
> 1. **Map CUDA threads to spatial positions.** Launch blocks over batch items and tiles of the flattened `H × W` plane. For the target shape, each thread loads four adjacent positions with `float4` and keeps four running minima in registers. At each channel, neighboring threads read contiguous addresses, so the loads are coalesced. Each thread handles all 64 channels for its positions; no cross-thread reduction is needed. Start with 128 threads per block and guard the last tile.
> 2. **Preserve the operation order.** Add `bias[c]` to each loaded value *before* comparing it with the running minimum. Traverse channels in order, keeping the first equal minimum and propagating NaNs as `torch.min` does. After the reduction, apply `tanhf` twice and write directly to `[N, 1, H, W]`. Do not use `--use_fast_math`. If gradients are needed, save the winning channel and the first `tanh` result for a custom autograd backward; inference does not need to write either.
> 3. **Build and call the extension from the same Python file.** Put the binding and launcher declaration in `cpp_sources`, and the launcher and `__global__` kernel in `cuda_sources`. Compile with `load_inline` outside the timed forward path and launch on PyTorch’s current CUDA stream. `ModelNew.forward` always uses the fused kernel after the bias-free convolution; there is no fallback to the original sequence.
> 
> Validate against the original model with identical weights, then benchmark warmed-up forwards on the A100. The profiler should show the standalone `aten::add_`, `aten::min`, and `aten::tanh` kernels replaced by one launch. The **4.59 ms** spent in those operations is the optimization target, not the expected savings: the fused kernel still has to read the convolution output, and the **13.95 ms** convolution is unchanged.

### Step 2: 1.3 -> 2.2, translate to CUDA (2.43x vs parent)

Code change: +424 / -183 lines ([step_2.diff](step_2.diff)). The agent's plan (before its code):

> **Selected optimization: replace the forward `F.conv2d` call with an inline CUDA convolution.** The profile puts 92% of GPU time in the convolution, so tuning the existing reduction alone cannot materially improve the 16.3 ms latency. At the benchmark shape, the convolution also writes a 2.11 GB tensor that the reduction immediately reads.
> 
> The replacement uses an A100 Tensor Core kernel specialized for the `16 → 64`, `3×3`, stride-one convolution. Each block stages the input patch for 64 adjacent output positions, and each warp computes all 64 channels for its 16 positions. Because the warp owns the entire channel reduction, it can apply the existing bias–min–double-tanh epilogue before storing anything. The kernel uses **three-product TF32 compensation**, not plain TF32: it accumulates the high × high product and both high × residual cross terms. Other convolution geometries use a general CUDA kernel, not the original PyTorch forward. Training keeps the original gradient routing and uses PyTorch for the convolution backward.
> 
> Here is the single-file implementation:

### Step 3: 2.2 -> 3.7, Cache redundantly computed data in shared memory (1.19x vs parent)

Code change: +102 / -45 lines ([step_3.diff](step_3.diff)). The agent's plan (before its code):

> ## Phase 3/8 — Optimization #3: Cache overlapping input rows in shared memory
> 
> Change `tensor_conv` from a **1-row × 64-column output tile** to a **4-row × 16-column output tile**. Keep the four-warp block and the same Tensor Core computation per warp. Instead of assigning all four warps to different parts of one output row, assign one warp to each of four adjacent output rows so they can share staged input rows.
> 
> The current kernel reloads and converts the same input row in up to three neighboring CTAs along `y`. A 4-row tile needs only six input rows for its four 3-row windows. Even after accounting for the extra horizontal halos, this changes the staging cost per CTA from `3 × 16 × 66 = 3,168` entries to `6 × 16 × 18 = 1,728`. Each entry requires an input load and a high/residual TF32 split. The packed-filter launch is already negligible in the profile; leave it alone.
> 
> ### Changes inside the existing `_CUDA` string
> 
> 1. **Change the tile and shared-memory layout.** Set `kTileX = 16`, add `kTileY = 4`, and set `kPitch = 24`. Size each of `sh_hi` and `sh_lo` to `(kTileY + 2) * 16 * kPitch` words. The two arrays now use **18 KiB per CTA**, down from **27 KiB**. A pitch of 24 keeps the four K lanes bank-conflict-free: their row offsets modulo 32 are `0, 24, 16, 8`, and `quad` adds `0..7`.
> 
> 2. **Stage the six input rows once per CTA.** Launch the tiled grid as `dim3((g.ow + 15) / 16, (g.oh + 3) / 4, g.n)`. In the kernel, set `by = 4 * blockIdx.y` and `bx = 16 * blockIdx.x`. Distribute the 96 `(input row, channel)` lines across the four warps as before, but use one load per participating lane: lanes `0..17` stage columns `bx + lane`. For each line, read input row `by + (line >> 4)` and channel `line & 15`. Zero-fill when either coordinate is outside the input; check the bounds before dereferencing.
> 
> 3. **Have warp `warp` consume shared rows `warp` through `warp + 2`.** Keep the existing `__syncthreads()`. After it, set `oy = by + warp` and return if `oy >= g.oh`. This return is warp-uniform, so the remaining warps can still use the existing full-mask shuffles. The indexing changes in the MMA loop and epilogue are:

### Step 4: 3.7 -> 4.2, Reuse intermediate results where possible (e.g. shared activations) (1.07x vs parent)

Code change: +150 / -76 lines ([step_4.diff](step_4.diff)). The agent's plan (before its code):

> **Select optimization 7: reuse intermediate results.** Change `tensor_conv` so each warp loads a packed filter fragment once and uses it for **two output rows**. Leave filter packing, the convolution arithmetic, and the Python interface unchanged.
> 
> The profile points to `tensor_conv`, not `pack_filters`. In the current kernel, each warp issues `18 × 8 = 144` packed-filter loads per lane to compute one row of 16 output sites. The neighboring warps request the same fragments. Cache hits can save DRAM traffic, but they do not eliminate those load instructions. Reusing each loaded `uint4` in registers for a second row cuts the packed-filter load count per output site in half on full tiles.
> 
> ### Changes to the existing single Python file
> 
> 1. **Change the tile from `4×16` to `8×16`, keeping 128 threads.** Set `kTileY = 2 * kWarps`. Warp `w` computes output rows `by + w` and `by + w + kWarps`. Keep `kPitch = 24` and the existing cooperative staging pattern. `kStageLines` now covers ten input rows, so the two shared arrays occupy 30 KiB per block instead of 18 KiB. The existing grid formula picks up the new tile height. Keep the barrier before any warp exits.
> 
> 2. **Process the eight output-channel tiles as two panels of four.** In each panel, keep separate `main` and `corr` accumulators for the two rows. This requires 64 accumulator floats per lane, the same as the current kernel, rather than the 128 that would be needed to keep all eight channel tiles live for both rows. For each K tile, load the A fragments for both rows; the second row’s shared-memory address is offset by `kWarps * 16 * kPitch`. Then, for each of the panel’s four channel tiles, load `b` once and issue the existing three MMAs for each row with that same `b`. Unroll the four-channel-tile loop so the accumulator indices are compile-time constants.
> 
> 3. **Carry the minimum across panels, then use the existing epilogue.** Keep two `Pick` values per row, one for each spatial position owned by the lane group. After each panel, update those picks in ascending channel order. After both panels, run the existing `warp_min<4>` reductions and guard each row’s stores independently. Preserve the per-channel K order, bias addition, tie and NaN handling, existing non-finite recomputation, and saved winners for backward. `ModelNew` continues to call the custom CUDA kernel through `load_inline`; no new fallback is needed.
> 
> ### What to verify on the A100
> 
> For the benchmark input, the launch drops from **131,072 to 65,536 blocks**. The tradeoff is that the two panels read the staged A fragments twice, and the larger shared-memory footprint can affect residency. The Tensor Core work per valid output is unchanged, so halving filter loads does **not** imply a 2× speedup.
> 
> Check the compiler report for register spills, then compare both kernel time and whole-forward CUDA-event time against the **5.45 ms** and **5.65 ms** baselines. Run the existing forward/backward checks and add output heights of 4, 5, 8, and 9 to exercise the second-row and final-tile boundaries.

### Step 5: 4.2 -> 5.3, Loop unrolling (#pragma unroll) (1.03x vs parent)

Code change: +35 / -30 lines ([step_5.diff](step_5.diff)). The agent's plan (before its code):

> **Phase 5 plan: apply optimization #3, loop unrolling, to the Tensor Core kernel’s K loop.**
> 
> `tensor_conv<false>` accounts for essentially all measured GPU time: 5.06 ms out of 5.06 ms. Its four-channel-tile loop is already unrolled, but the enclosing 18-iteration K loop is explicitly rolled. Each iteration decomposes `k` into a filter row, filter column, and input-channel half before it can address the shared-memory fragments and packed weights.
> 
> Split that loop into **three filter rows with six fully unrolled steps per row**. Each unrolled step then has a constant filter-column offset, input-channel-half offset, and packed-weight offset. This removes the runtime tap decomposition and most of the K-loop control without duplicating the entire 18-step instruction body. Keep the outer channel-panel loop rolled so the accumulator footprint does not grow by design.
> 
> In the existing Python file, replace only the `for (int k = 0; k < kKTiles; ++k)` loop and its pragma inside `_CUDA`’s `tensor_conv` with:

### Step 6: 5.3 -> 6.5, (unlabeled) (1.61x vs parent)

Code change: +446 / -410 lines ([step_6.diff](step_6.diff)). The agent's plan (before its code):

> The dominant cost is the **18 TF32 K-steps per output tile**, not filter packing. The original kernel uses three `m16n8k8` instructions per step to recover FP32-like accuracy. On A100, an FP16 `m16n8k16` instruction covers all 16 input channels for a filter tap at once. The optimization below keeps the three-term correction but changes its arithmetic representation, cutting the tile from 18 K-steps to nine.
> 
> This is **not** a cast of the convolution to FP16. For each operand \(a\), the kernel represents \(256a\) as a high FP16 value plus a scaled FP16 residual. It accumulates high×high and both cross terms in FP32, then undoes the power-of-two scales before adding bias. The scaling keeps small residuals from being rounded away prematurely. The kernel retains the fused minimum and double `tanh`, and saves the winning channel for backward.
> 
> For non-finite or out-of-range operands, a separate spatial FP32 implementation handles the affected tiles; it does not call the original TF32 kernel. I have not measured this version on the target A100. The instruction-count reduction targets the reported 4.83 ms kernel directly, but it does not imply a 2× end-to-end speedup: operand loads, staging, and the epilogue still cost time.

### Step 7: 6.5 -> 8.15, (unlabeled) (1.17x vs parent)

Code change: +516 / -546 lines ([step_7.diff](step_7.diff)). The agent's plan (before its code):

> I would change **where the kernel spends precision**. The current kernel computes the high product and both residual cross-products for every output channel, even though it keeps only one channel per pixel. The replacement below uses **one FP16 tensor-core pass to shortlist channels**, then recomputes only the shortlisted channels in FP32 before choosing the winner.
> 
> The shortlist is not a fixed top-\(k\), and it does not trust the FP16 argmin. It uses the observed input and weight quantization errors, plus an accumulation allowance, to retain channels that could still win. For the benchmark shape, the screening pass issues **144 rather than 432 MMA instructions per warp per full tile**. FP32 refinement, mask handling, and the larger shared-memory footprint consume part of that saving. The expected benefit is greatest when the minimum is well separated; near ties cost more because more channels survive screening. I have not measured this replacement on the A100, so the instruction-count reduction is not a latency claim.

