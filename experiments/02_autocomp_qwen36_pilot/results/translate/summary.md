| Problem | Kernels | static check: no CUDA kernel | static check: other (e.g. `pass`) | build / load failed | wrong output or runtime error | eval crashed or timed out | correct, but CUDA never compiled (PyTorch only) | correct (real CUDA) | Best real kernel | Max prompt tok | Max output tok | Calls at 60K cap | Time (min) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| L1 #23 | 28 | 3 | 0 | 5 | 6 | 0 | 0 | 14 | 13.1 ms: 1.22x eager (16.0), 0.93x compile (12.2) | 13797 | 60000 | 2 | 84 |
| L2 #45 | 16 | 5 | 6 | 3 | 2 | 0 | 0 | 0 | none | 2372 | 17181 | 0 | 18 |
| L3 #30 | 20 | 10 | 0 | 8 | 1 | 0 | 1 | 0 | none | 27804 | 18146 | 0 | 28 |
