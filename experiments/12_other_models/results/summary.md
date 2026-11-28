# Experiment 12: Closed-Source Model Comparison (Luna Price Tier)

| Model | Problem | Best Kernel | vs Eager | vs `torch.compile` | % of `T_SOL` | Correct Kernels | Predictions Confirmed | LLM Calls | Cost |
|---|---|---|---|---|---|---|---|---|---|
| `gpt-6-luna (exp08/09)` | L2_25 | 7.83 ms | 2.64x | 1.24x | 8% | 70/112 | 11/70 (16%) | 224 | $0.53 |
| `gpt-6-luna (exp08/09)` | L2_26 | 4.42 ms | 2.55x | 1.33x | 36% | 98/116 | 22/98 (22%) | 232 | $0.63 |
| `gpt-6-luna (exp08/09)` | L1_88 | 0.40 ms | 8.82x | 1.15x | 97% | 90/116 | 10/90 (11%) | 232 | $0.49 |
| `gemini` | L1_88 | 0.40 ms | 8.85x | 1.12x | 97% | 20/20 | 8/20 (40%) | 72 | $1.05 |
| `gemini` | L2_25 | 7.92 ms | 2.65x | 1.24x | 8% | 3/12 | 3/3 (100%) | 48 | $0.81 |
| `gemini` | L2_26 | 5.92 ms | 1.90x | 0.99x | 27% | 10/20 | 8/10 (80%) | 72 | $1.16 |
| `haiku` | L1_88 | 0.41 ms | 8.59x | 1.10x | 95% | 109/116 | 4/109 (4%) | 318 | $0.48 |
| `haiku` | L2_25 | 7.25 ms | 2.89x | 1.34x | 8% | 66/116 | 11/66 (17%) | 285 | $1.25 |
| `haiku` | L2_26 | 4.37 ms | 2.57x | 1.34x | 37% | 67/113 | 19/67 (28%) | 287 | $1.22 |
