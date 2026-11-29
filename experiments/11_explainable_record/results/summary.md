### L2_26

| Arm | Best kernel vs eager / compile | Best ms after each round | Wasted steps | Retries of refuted ideas | Right but useless | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Plans citing the record | Plan prompt | Wall-clock | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `control` | 2.43x / 1.29x (3.95 ms) | 6.60 / 5.27 / 5.01 / 5.00 / 4.12 / 3.97 / 3.96 / 3.91 | 36/96 (38%) | 32/96 (33%) | 16/62 (26%) | 76% (87% / 75% / 67%) | 1/96 | 4.0K | 418 min | $0.54 |
| `raw` | 2.46x / 1.31x (3.90 ms) | 6.61 / 5.28 / 4.59 / 4.04 / 3.98 / 3.96 / 3.95 / 3.85 | 49/96 (51%) | 37/89 (42%) | 20/46 (43%) | 74% (80% / 73% / 68%) | 0/96 | 6.6K | 418 min | $0.61 |
| `explainable` | 2.45x / 1.30x (3.91 ms) | 6.43 / 5.02 / 4.64 / 4.15 / 3.97 / 3.92 / 3.87 / 3.87 | 56/96 (58%) | 29/82 (35%) | 23/42 (55%) | 73% (67% / 84% / 68%) | 0/96 | 7.2K | 375 min | $0.66 |

Steps predicting each hardware mechanism (optimize rounds): planned / faster than the parent

| Mechanism | `control` | `raw` | `explainable` |
|---|---|---|---|
| instructions_down | 60 / 34 | 52 / 29 | 35 / 21 |
| dram_bytes_down | 22 / 13 | 18 / 6 | 18 / 5 |
| bank_conflicts_down | 3 / 2 | 8 / 2 | 21 / 2 |
| fewer_launches | 6 / 3 | 12 / 3 | 8 / 2 |
| sm_busy_up | 7 / 0 | 8 / 0 | 5 / 0 |
| occupancy_up | 1 / 1 | 1 / 0 | 1 / 0 |
| l2_hit_up | 2 / 0 | 1 / 0 | 0 / 0 |
| tensor_cores_up | 0 / 0 | 1 / 0 | 1 / 0 |

### L3_43

| Arm | Best kernel vs eager / compile | Best ms after each round | Wasted steps | Retries of refuted ideas | Right but useless | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Plans citing the record | Plan prompt | Wall-clock | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `control` | 2.37x / 2.04x (13.04 ms) | 46.80 / 28.70 / 20.30 / 12.90 / 12.90 / 12.90 / 12.90 / 12.90 | 84/92 (91%) | 1/92 (1%) | 0/7 (0%) | 55% (55% / - / -) | 0/92 | 4.4K | 181 min | $0.50 |
| `raw` | 1.50x / 1.29x (20.23 ms) | 20.80 / 20.80 / 20.80 / 20.80 / 20.80 / 20.80 / 20.80 / 20.50 | 85/96 (89%) | 9/96 (9%) | 0/9 (0%) | 55% (52% / 71% / 38%) | 0/96 | 5.1K | 264 min | $0.53 |
| `explainable` | 1.13x / 0.97x (27.14 ms) | 66.70 / 27.90 / 27.90 / 27.90 / 27.90 / 27.20 / 27.20 / 27.20 | 85/96 (89%) | 16/96 (17%) | 1/10 (10%) | 56% (61% / 52% / 42%) | 0/96 | 5.5K | 248 min | $0.56 |

Steps predicting each hardware mechanism (optimize rounds): planned / faster than the parent

| Mechanism | `control` | `raw` | `explainable` |
|---|---|---|---|
| tensor_cores_up | 25 / 4 | 77 / 0 | 74 / 0 |
| dram_bytes_down | 67 / 1 | 4 / 2 | 5 / 1 |
| fewer_launches | 69 / 1 | 1 / 1 | 0 / 0 |
| instructions_down | 0 / 0 | 13 / 6 | 19 / 10 |
| sm_busy_up | 3 / 3 | 6 / 5 | 1 / 0 |
| occupancy_up | 0 / 0 | 3 / 3 | 2 / 0 |

