### A. Explainer fidelity, same steps (the `none` run's steps)

| Explainer | Steps | Claims | Verified | Refuted | Unverifiable | Fidelity | source / hardware / amount | Coverage |
|---|---|---|---|---|---|---|---|---|
| plan prediction (AutoComp) | 63 | 259 | 155 | 102 | 2 | 60% | 86% / 35% / 60% | 84% |
| `diff` | 69 | 261 | 87 | 34 | 140 | 33% | 89% / 42% / 0% | 63% |
| `grounded` | 69 | 369 | 307 | 56 | 6 | 83% | 90% / 70% / 93% | 95% |

### B. Search with notes

| Mode | Steps (correct) | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Fidelity (source / hardware / amount) | Coverage | Shuffle control (source / hardware / amount) | Best kernel vs eager / compile | Wall-clock | Cost (explanations) |
|---|---|---|---|---|---|---|---|---|
| `none` | 112 (69) | 60% (37% / 71% / 69%) | 60% (86% / 35% / 60%) | 84% | - | 2.96x / 1.38x (6.64 ms) | 91 min | $0.59 ($0.00) |
| `diff` | 116 (64) | 63% (55% / 65% / 70%) | 35% (94% / 32% / 0%) | 39% | 13% / 43% / 0% | 2.82x / 1.31x (6.99 ms) | 88 min | $0.65 ($0.04) |
| `grounded` | 104 (53) | 66% (38% / 75% / 74%) | 83% (93% / 66% / 95%) | 93% | 14% / 17% / 47% | 2.98x / 1.38x (6.59 ms) | 84 min | $0.58 ($0.04) |
