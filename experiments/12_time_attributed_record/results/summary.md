### L2_26_seed11

| Arm | Best kernel vs eager / compile | Best ms after each round | Wasted steps | Retries of refuted ideas | Right but useless | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Plans citing the record | Plan prompt | Wall-clock | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `attributed` | 2.47x / 1.31x (3.88 ms) | 5.20 / 5.04 / 4.12 / 4.00 / 4.00 / 3.98 / 3.85 / 3.85 | 48/96 (50%) | 38/95 (40%) | 19/41 (46%) | 67% (67% / 74% / 61%) | 1/96 | 6.9K | 359 min | $0.69 |

Steps predicting each hardware mechanism (optimize rounds): planned / faster than the parent

| Mechanism | `attributed` |
|---|---|
| instructions_down | 38 / 13 |
| dram_bytes_down | 25 / 9 |
| bank_conflicts_down | 17 / 6 |
| sm_busy_up | 16 / 7 |
| fewer_launches | 9 / 4 |
| l2_hit_up | 1 / 0 |

### L2_26_seed12

| Arm | Best kernel vs eager / compile | Best ms after each round | Wasted steps | Retries of refuted ideas | Right but useless | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Plans citing the record | Plan prompt | Wall-clock | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `control` | 2.41x / 1.28x (3.97 ms) | 6.60 / 5.28 / 4.61 / 4.15 / 3.96 / 3.92 / 3.92 / 3.92 | 36/96 (38%) | 34/96 (35%) | 7/38 (18%) | 73% (74% / 75% / 69%) | 0/96 | 4.4K | 370 min | $0.56 |
| `raw` | 2.43x / 1.29x (3.94 ms) | 6.44 / 5.02 / 4.30 / 4.11 / 3.96 / 3.94 / 3.91 / 3.91 | 59/96 (61%) | 31/95 (33%) | 21/35 (60%) | 57% (59% / 64% / 48%) | 2/96 | 6.6K | 353 min | $0.63 |
| `attributed` | 2.47x / 1.30x (3.89 ms) | 6.44 / 5.10 / 4.50 / 3.96 / 3.88 / 3.86 / 3.86 / 3.85 | 39/96 (41%) | 48/93 (52%) | 6/35 (17%) | 59% (68% / 55% / 54%) | 0/96 | 7.4K | 363 min | $0.72 |

Steps predicting each hardware mechanism (optimize rounds): planned / faster than the parent

| Mechanism | `control` | `raw` | `attributed` |
|---|---|---|---|
| instructions_down | 57 / 31 | 52 / 15 | 42 / 25 |
| dram_bytes_down | 14 / 7 | 17 / 6 | 25 / 6 |
| sm_busy_up | 19 / 3 | 10 / 4 | 18 / 5 |
| fewer_launches | 8 / 4 | 13 / 6 | 10 / 2 |
| bank_conflicts_down | 2 / 2 | 9 / 0 | 6 / 3 |
| occupancy_up | 0 / 0 | 4 / 0 | 1 / 0 |
| tensor_cores_up | 1 / 0 | 1 / 0 | 1 / 0 |
| registers_down | 0 / 0 | 2 / 0 | 0 / 0 |
| l1_hit_up | 0 / 0 | 0 / 0 | 1 / 0 |
| l2_hit_up | 0 / 0 | 0 / 0 | 1 / 0 |

