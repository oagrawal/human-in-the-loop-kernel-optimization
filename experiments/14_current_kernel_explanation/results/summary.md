### L2_25_seed14

| Arm | Best kernel vs eager / compile | Best ms after each round | Wasted steps | Retries of refuted ideas | Right but useless | Prediction accuracy: all (rounds 3-4 / 5-6 / 7-8) | Plans citing the record | Plan prompt | Wall-clock | Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| `control` | 2.49x / 1.16x (7.89 ms) | 16.40 / 16.40 / 8.14 / 7.97 / 7.97 / 7.97 / 7.89 / 7.89 | 73/96 (76%) | 35/96 (36%) | 7/14 (50%) | 56% (52% / 60% / 56%) | 0/96 | 3.9K | 266 min | $0.54 |
| `current_raw` | 2.76x / 1.28x (7.02 ms) | 11.00 / 8.06 / 7.68 / 7.61 / 7.32 / 7.01 / 7.01 / 6.97 | 73/96 (76%) | 20/96 (21%) | 7/18 (39%) | 64% (72% / 60% / 57%) | 0/96 | 4.4K | 225 min | $0.58 |
| `current_explained` | 2.62x / 1.21x (7.49 ms) | 16.30 / 16.30 / 16.30 / 8.09 / 7.85 / 7.57 / 7.55 / 7.43 | 68/96 (71%) | 33/96 (34%) | 10/24 (42%) | 57% (31% / 68% / 69%) | 0/96 | 4.0K | 266 min | $0.56 |
| `current_explained_solcode` | 2.98x / 1.38x (6.55 ms) | 16.20 / 16.20 / 16.20 / 8.07 / 6.87 / 6.54 / 6.53 / 6.53 | 59/96 (61%) | 43/95 (45%) | 22/34 (65%) | 51% (27% / 69% / 54%) | 0/96 | 4.4K | 271 min | $3.29 |

Steps predicting each hardware mechanism (optimize rounds): planned / faster than the parent

| Mechanism | `control` | `current_raw` | `current_explained` | `current_explained_solcode` |
|---|---|---|---|---|
| tensor_cores_up | 36 / 0 | 37 / 3 | 48 / 8 | 39 / 0 |
| dram_bytes_down | 11 / 0 | 46 / 0 | 28 / 1 | 42 / 3 |
| instructions_down | 30 / 7 | 36 / 19 | 24 / 16 | 10 / 9 |
| sm_busy_up | 19 / 8 | 4 / 0 | 8 / 3 | 14 / 9 |
| fewer_launches | 3 / 0 | 14 / 0 | 4 / 0 | 11 / 0 |
| l1_hit_up | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

