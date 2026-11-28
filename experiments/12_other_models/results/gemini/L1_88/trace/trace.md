# Optimization trace: Prob(kb-level1, 88)

Run: `/work/10692/ayuj/ls6/hitl-models/experiments/12_other_models/runs/gemini/L1_88`

| | |
|---|---|
| Search | 2 rounds finished (2 translate + 0 optimize), beam 4, 4 plans per kernel |
| Kernels generated | 20 (20 correct real CUDA, 0 correct but PyTorch only) |
| Reference | eager -, torch.compile - (median over this run's evals) |
| Best real-CUDA kernel | 1.1: 0.41 ms, **8.53x eager**, - torch.compile |
| Wall-clock | 38 min |

## Best kernel's path

Each step applies one plan to its parent. *Technique* is what the agent's plan says it applies (not verified). Speedups are latency ratios vs the starting code's latency in this run.

| Step | Kernel | Round | Technique (agent's claim) | Plan says | Latency | vs parent | vs reference |
|---|---|---|---|---|---|---|---|
| 0 | 0 | start | - | PyTorch reference | 3.53 ms | - | 1.00x |
| 1 | 1.1 | translate | translate to CUDA | To optimize the GELU activation function, we need to address the inefficiency caused by the multiple PyTorch kernel l... | 0.41 ms | 8.53x | 8.53x |

## Every kernel

`kept` = selected for the beam (a parent for the next round).

| Kernel | Parent | Round | Technique (agent's claim) | Outcome | Latency | vs parent | kept |
|---|---|---|---|---|---|---|---|
| 0 | - | start | - | start (PyTorch reference) | 3.53 ms | - | yes |
| 1.0 | 0 | translate | translate to CUDA | correct (real CUDA) | 0.42 ms | 8.33x | yes |
| 1.1 | 0 | translate | translate to CUDA | correct (real CUDA) | 0.41 ms | 8.53x | yes |
| 1.2 | 0 | translate | translate to CUDA | correct (real CUDA) | 0.42 ms | 8.47x | yes |
| 1.3 | 0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.54 ms | 6.55x | yes |
| 2.0 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.41 ms | 1.00x | yes |
| 2.1 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.45 ms | 0.93x |  |
| 2.2 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.41 ms | 1.00x | yes |
| 2.3 | 1.1 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.66 ms | 0.63x |  |
| 2.4 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.87 ms | 0.48x |  |
| 2.5 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.46 ms | 0.90x |  |
| 2.6 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.47 ms | 0.90x |  |
| 2.7 | 1.2 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.62 ms | 0.67x |  |
| 2.8 | 1.0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.46 ms | 0.92x |  |
| 2.9 | 1.0 | translate | translate to CUDA | correct (real CUDA) | 0.46 ms | 0.91x |  |
| 2.10 | 1.0 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.42 ms | 1.00x |  |
| 2.11 | 1.0 | translate | translate to CUDA | correct (real CUDA) | 0.41 ms | 1.02x | yes |
| 2.12 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.41 ms | 1.30x |  |
| 2.13 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.41 ms | 1.30x |  |
| 2.14 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.42 ms | 1.29x |  |
| 2.15 | 1.3 | translate | Convert a PyTorch operation to inline CUDA C++ code | correct (real CUDA) | 0.47 ms | 1.16x |  |

## Techniques tried

Per menu item the agent claimed. *Faster* = correct real-CUDA kernel >2% faster than its parent.

| Technique (agent's claim) | Tried | Correct | Faster than parent | Best gain over parent |
|---|---|---|---|---|
| Convert a PyTorch operation to inline CUDA C++ code | 15 | 15 | 5 | 6.55x |
| translate to CUDA | 5 | 5 | 4 | 8.53x |

## Search tree

Bold border: best kernel's path. Green: correct real CUDA. Red: failed. Grey: correct but PyTorch only.

```mermaid
flowchart LR
  n0["0<br/>start<br/>3.5 ms"]
  n1_0["1.0<br/>translate to CUDA<br/>0.4 ms"]
  n0 --> n1_0
  n1_1["1.1<br/>translate to CUDA<br/>0.4 ms"]
  n0 --> n1_1
  n1_2["1.2<br/>translate to CUDA<br/>0.4 ms"]
  n0 --> n1_2
  n1_3["1.3<br/>Convert a PyTorch operation to inline <br/>0.5 ms"]
  n0 --> n1_3
  n2_0["2.0<br/>Convert a PyTorch operation to inline <br/>0.4 ms"]
  n1_1 --> n2_0
  n2_1["2.1<br/>Convert a PyTorch operation to inline <br/>0.4 ms"]
  n1_1 --> n2_1
  n2_2["2.2<br/>Convert a PyTorch operation to inline <br/>0.4 ms"]
  n1_1 --> n2_2
  n2_3["2.3<br/>Convert a PyTorch operation to inline <br/>0.7 ms"]
  n1_1 --> n2_3
  n2_4["2.4<br/>Convert a PyTorch operation to inline <br/>0.9 ms"]
  n1_2 --> n2_4
  n2_5["2.5<br/>Convert a PyTorch operation to inline <br/>0.5 ms"]
  n1_2 --> n2_5
  n2_6["2.6<br/>Convert a PyTorch operation to inline <br/>0.5 ms"]
  n1_2 --> n2_6
  n2_7["2.7<br/>Convert a PyTorch operation to inline <br/>0.6 ms"]
  n1_2 --> n2_7
  n2_8["2.8<br/>Convert a PyTorch operation to inline <br/>0.5 ms"]
  n1_0 --> n2_8
  n2_9["2.9<br/>translate to CUDA<br/>0.5 ms"]
  n1_0 --> n2_9
  n2_10["2.10<br/>Convert a PyTorch operation to inline <br/>0.4 ms"]
  n1_0 --> n2_10
  n2_11["2.11<br/>translate to CUDA<br/>0.4 ms"]
  n1_0 --> n2_11
  n2_12["2.12<br/>Convert a PyTorch operation to inline <br/>0.4 ms"]
  n1_3 --> n2_12
  n2_13["2.13<br/>Convert a PyTorch operation to inline <br/>0.4 ms"]
  n1_3 --> n2_13
  n2_14["2.14<br/>Convert a PyTorch operation to inline <br/>0.4 ms"]
  n1_3 --> n2_14
  n2_15["2.15<br/>Convert a PyTorch operation to inline <br/>0.5 ms"]
  n1_3 --> n2_15
  classDef ok fill:#d4edda,stroke:#2e7d32
  classDef bad fill:#f8d7da,stroke:#c62828
  classDef py fill:#e9ecef,stroke:#6c757d
  classDef path stroke-width:4px
  class n0 ok
  class n1_0 ok
  class n1_1 ok
  class n1_2 ok
  class n1_3 ok
  class n2_0 ok
  class n2_1 ok
  class n2_2 ok
  class n2_3 ok
  class n2_4 ok
  class n2_5 ok
  class n2_6 ok
  class n2_7 ok
  class n2_8 ok
  class n2_9 ok
  class n2_10 ok
  class n2_11 ok
  class n2_12 ok
  class n2_13 ok
  class n2_14 ok
  class n2_15 ok
  class n0,n1_1 path
```

## Step details

### Step 1: 0 -> 1.1, translate to CUDA (8.53x vs parent)

Code change: +84 / -7 lines ([step_1.diff](step_1.diff)). The agent's plan (before its code):

> To optimize the GELU activation function, we need to address the inefficiency caused by the multiple PyTorch kernel launches for each mathematical operation (e.g., `pow`, `add`, `tanh`, `mul`). These operations are memory-bound; each PyTorch kernel reads the entire input tensor from DRAM, processes it, and writes the result back to DRAM. By fusing these operations into a single custom CUDA kernel, we can reduce the number of DRAM accesses to exactly one read (the input) and one write (the output).
> 
> This fusion approach ensures that the computation is as close to the memory bandwidth limit ("speed of light") as possible, minimizing unnecessary kernel launches and intermediate buffer writes. The implementation uses `torch.utils.cpp_extension.load_inline` to compile the custom CUDA kernel on the fly.

