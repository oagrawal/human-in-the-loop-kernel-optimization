### A. Explainer fidelity, same steps (the `none` run's steps)

| Explainer | Steps | Claims | Verified | Refuted | Unverifiable | Fidelity | source / hardware / amount | Coverage |
|---|---|---|---|---|---|---|---|---|
| plan prediction (AutoComp) | 6 | 25 | 10 | 8 | 7 | 40% | 100% / 0% / 33% | 11% |
| `diff` | 15 | 72 | 27 | 6 | 39 | 38% | 81% / 38% / 0% | 38% |
| `grounded` | 15 | 84 | 60 | 18 | 6 | 71% | 69% / 82% / 63% | 64% |

### B. Search with notes

| Mode | Steps (correct) | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Fidelity (source / hardware / amount) | Coverage | Shuffle control | Best kernel vs eager / compile | Wall-clock | Cost (explanations) |
|---|---|---|---|---|---|---|---|---|
| `none` | 116 (15) | 40% (40% / - / -) | 40% (100% / 0% / 33%) | 11% | - | 2.85x / 1.32x (6.92 ms) | 34 min | $0.50 ($0.00) |
| `diff` | 116 (64) | 63% (55% / 65% / 70%) | 35% (94% / 32% / 0%) | 39% | 25% | 2.82x / 1.31x (6.99 ms) | 88 min | $0.65 ($0.04) |
| `grounded` | 104 (53) | 66% (38% / 75% / 74%) | 83% (93% / 66% / 95%) | 93% | 67% | 2.98x / 1.38x (6.59 ms) | 84 min | $0.58 ($0.04) |
