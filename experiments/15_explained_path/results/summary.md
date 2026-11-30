### L2_25_seed14

| Arm | Best kernel vs eager / compile | Best ms after each round | Wasted steps | Retries of refuted ideas | Right but useless | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Plans citing the record | Plan prompt | Wall-clock | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `current_raw` | 2.95x / 1.37x (6.68 ms) | 10.30 / 7.50 / 7.16 / 7.16 / 6.97 / 6.97 / 6.95 / 6.63 | 81/96 (84%) | 16/96 (17%) | 19/26 (73%) | 64% (64% / 60% / 70%) | 0/96 | 4.2K | 284 min | $0.63 |
| `path_unchecked` | 2.95x / 1.39x (6.56 ms) | 10.10 / 7.40 / 6.93 / 6.62 / 6.62 / 6.51 / 6.51 / 6.47 | 73/96 (76%) | 29/95 (31%) | 10/15 (67%) | 56% (66% / 48% / 49%) | 0/96 | 4.8K | 309 min | $0.76 |
| `path_checked` | 2.89x / 1.35x (6.76 ms) | 10.30 / 7.50 / 6.72 / 6.65 / 6.65 / 6.63 / 6.63 / 6.63 | 82/96 (85%) | 24/96 (25%) | 16/21 (76%) | 57% (57% / 54% / 58%) | 0/96 | 4.6K | 299 min | $0.72 |
| `tree_checked` | 2.97x / 1.38x (6.57 ms) | 7.56 / 7.56 / 7.31 / 7.26 / 7.07 / 6.70 / 6.55 / 6.55 | 58/96 (60%) | 39/96 (41%) | 7/24 (29%) | 65% (65% / 71% / 60%) | 1/96 | 6.1K | 339 min | $0.77 |

Steps predicting each hardware mechanism (optimize rounds): planned / faster than the parent

| Mechanism | `current_raw` | `path_unchecked` | `path_checked` | `tree_checked` |
|---|---|---|---|---|
| dram_bytes_down | 53 / 0 | 54 / 2 | 57 / 3 | 31 / 1 |
| instructions_down | 28 / 12 | 31 / 15 | 28 / 9 | 54 / 30 |
| tensor_cores_up | 25 / 0 | 31 / 0 | 31 / 0 | 16 / 0 |
| fewer_launches | 11 / 0 | 15 / 0 | 18 / 2 | 9 / 0 |
| sm_busy_up | 12 / 3 | 10 / 3 | 9 / 2 | 9 / 3 |
| occupancy_up | 2 / 0 | 0 / 0 | 0 / 0 | 3 / 2 |
| l1_hit_up | 0 / 0 | 0 / 0 | 1 / 0 | 0 / 0 |
| registers_down | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 1 |

