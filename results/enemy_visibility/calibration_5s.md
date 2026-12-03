# W6 calibration and cost threshold (fixed split)

- chosen calibrator (validation Brier): **platt**
- test Brier 0.127, ECE 0.039
- bootstrap: 1000 row resamples
- test: 665 rows / 150 rotations from 2 matches

| method | AP | AUC | Brier | ECE |
|---|---:|---:|---:|---:|
| raw | 0.562 | 0.846 | 0.162 | 0.185 |
| platt | 0.562 | 0.846 | 0.127 | 0.039 |
| isotonic | 0.540 | 0.841 | 0.131 | 0.050 |

| cost ratio (missed/false) | threshold | cost/decision | P | R | false R | missed R |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.43 | 0.199 | 0.550 | 0.660 | 0.157 | 0.340 |
| 1.5 | 0.33 | 0.255 | 0.502 | 0.727 | 0.210 | 0.273 |
| 2 | 0.33 | 0.286 | 0.502 | 0.727 | 0.210 | 0.273 |
| 2.5 | 0.33 | 0.317 | 0.502 | 0.727 | 0.210 | 0.273 |
| 3 | 0.28 | 0.319 | 0.492 | 0.807 | 0.243 | 0.193 |
| fixed 0.6 | 0.60 | 0.349 | 0.632 | 0.320 | 0.054 | 0.680 |

The deployed artifact uses out-of-fold Platt calibration over all matches and the threshold selected there; this table is the held-out research check.
