# Ring numerical tables

The archive contains 299 runs including 187 completions, with 26399 numerical force evaluations after counting shared continuation prefixes once. Timings measure the concurrent machine and include setup. Bounds use the arithmetic conditions in the main report. Blank entries have no available measurement.

## T=8 at the transition reference rate

The following values are the smallest actually tested caps within the product-metric, charge-resolved midpoint runs. The refined column requires independently scored passing runs at two time steps, with change at most one fifth of the target. Force and work caps are recorded for each pair in the CSV. The necessary single-cut rank comes from an independent exact finite-ring reference. The reference-only entries extend beyond dynamic validation.

| Sites | Necessary rank | Ambient observed | Ambient refined | Galerkin observed | Galerkin refined |
|---|---|---|---|---|---|
| 6 | 8 | 8 | 8 | 8 | 8 |
| 8 | 12 | 12 | 12 | 12 | 12 |
| 10 | 17 | 20 | 20 | 20 | 20 |
| 12 | 21 | 24 | 24 | 24 | 24 |
| 14 | 26 | — | — | 32 | — |
| 16 | 28 | — | — | — | — |
| 18 | 31 | — | — | — | — |
| 20 | 33 | — | — | — | — |

## Finite-bond trajectories

The final column is the maximum error over common observation times through the time reached. The terminal signed error refers to the last accepted root, even if the run stopped before its requested horizon.

| Sites | Root cap | Initial work cap | Arm | Status | Time reached | Terminal signed error | Peak sampled | Reason |
|---|---|---|---|---|---|---|---|---|
| 6 | 4 | 16 | A | completed | 8 | 0.052189 | 0.052189 | — |
| 6 | 4 | 16 | G | completed | 8 | 0.052189 | 0.052189 | — |
| 6 | 8 | 16 | A | completed | 8 | 2.2986e-05 | 0.0024515 | — |
| 6 | 8 | 16 | G | completed | 8 | 2.2986e-05 | 0.0024515 | — |
| 8 | 4 | 16 | A | completed | 8 | 0.087309 | 0.087309 | — |
| 8 | 4 | 16 | G | completed | 8 | 0.075125 | 0.075125 | — |
| 8 | 8 | 16 | A | completed | 8 | 0.006154 | 0.0086327 | — |
| 8 | 8 | 16 | G | completed | 8 | 0.006154 | 0.0086327 | — |
| 8 | 12 | 16 | A | completed | 8 | 0.00042172 | 0.0029379 | — |
| 8 | 12 | 16 | G | completed | 8 | 0.00042172 | 0.0029379 | — |
| 10 | 20 | 32 | A | completed | 8 | 0.00040344 | 0.0013529 | — |
| 10 | 20 | 32 | G | completed | 8 | 0.00040344 | 0.0013529 | — |
| 12 | 24 | 64 | A | completed | 8 | 0.00076999 | 0.0015862 | — |
| 12 | 24 | 64 | A | completed | 8 | 0.00076999 | 0.0015862 | — |
| 12 | 24 | 64 | A | failed | 5.2 | 0.00069486 | 0.0015862 | wall_budget |
| 12 | 24 | 64 | G | completed | 8 | 0.00077327 | 0.0015863 | — |
| 14 | 28 | 96 | G | completed | 8 | 0.0010803 | 0.0018225 | — |
| 14 | 28 | 96 | G | failed | 5.4 | 0.0010112 | 0.0018225 | uncertified_stored_sign |
| 14 | 32 | 96 | A | failed | 1 | 0.00097627 | 0.0018224 | wall_budget |
| 14 | 32 | 96 | G | completed | 8 | 0.00059934 | 0.0018225 | — |
| 14 | 32 | 96 | G | failed | 1.7 | 0.00047395 | 0.0018225 | uncertified_stored_sign |
| 16 | 2 | 24 | A | completed | 8 | 0.4121 | 0.4121 | — |
| 16 | 2 | 24 | G | completed | 8 | 0.30178 | 0.30178 | — |
| 20 | 2 | 24 | A | completed | 8 | 0.46239 | 0.46239 | — |
| 20 | 2 | 24 | G | completed | 8 | 0.3385 | 0.3385 | — |
| 24 | 2 | 24 | A | completed | 8 | — | — | — |
| 24 | 2 | 24 | G | completed | 8 | — | — | — |
| 32 | 2 | 24 | A | completed | 8 | — | — | — |
| 32 | 2 | 24 | A | failed | 6.8 | — | — | wall_budget |
| 32 | 2 | 24 | G | completed | 8 | — | — | — |

## Near-stationarity and local preparations

Horizons for stationary runs were chosen offline. The table records both the requested time and the attained time. Local perturbations include their initial cap error.

| Sites | Rate | Prep | Arm | Target time | Attained | Initial root error | Terminal signed error | True stationary distance at sample | Stop reason |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 0.15 | local | A | 0.5 | 0.5 | 0.025477 | 0.028077 | 0.019822 | — |
| 6 | 0.15 | local | G | 0.5 | 0.5 | 0.025477 | 0.028077 | 0.019822 | — |
| 6 | 0.44 | local | A | 0.5 | 0.5 | 0.039787 | 0.047295 | 0.021251 | — |
| 6 | 0.44 | local | G | 0.5 | 0.5 | 0.039787 | 0.047295 | 0.021251 | — |
| 6 | 0.8 | local | A | 0.5 | 0.5 | 0.021916 | 0.026632 | 0.026913 | — |
| 6 | 0.8 | local | G | 0.5 | 0.5 | 0.021916 | 0.026632 | 0.026913 | — |
| 6 | 0.15 | uniform | A | 16 | 16 | 7.3801e-16 | 0.029261 | 3.0649e-07 | — |
| 6 | 0.15 | uniform | G | 16 | 16 | 7.3801e-16 | 0.029261 | 3.0649e-07 | — |
| 6 | 0.44 | uniform | A | 16 | 16 | 7.3801e-16 | 0.052379 | 9.3506e-07 | — |
| 6 | 0.44 | uniform | G | 16 | 16 | 7.3801e-16 | 0.052379 | 9.3506e-07 | — |
| 6 | 0.8 | uniform | A | 16 | 16 | 7.3801e-16 | 0.027864 | 1.4655e-06 | — |
| 6 | 0.8 | uniform | G | 16 | 16 | 7.3801e-16 | 0.027864 | 1.4655e-06 | — |
| 8 | 0.15 | local | A | 0.5 | 0.5 | 0.0522 | 0.052705 | 0.015516 | — |
| 8 | 0.15 | local | G | 0.5 | 0.5 | 0.0522 | 0.052294 | 0.015516 | — |
| 8 | 0.44 | local | A | 0.5 | 0.5 | 0.075428 | 0.07564 | 0.018096 | — |
| 8 | 0.44 | local | G | 0.5 | 0.5 | 0.075428 | 0.074139 | 0.018096 | — |
| 8 | 0.8 | local | A | 0.5 | 0.5 | 0.043203 | 0.049275 | 0.026099 | — |
| 8 | 0.8 | local | G | 0.5 | 0.5 | 0.043203 | 0.048718 | 0.026099 | — |
| 8 | 0.15 | uniform | A | 32 | 16.6 | 1.0653e-15 | 0.059122 | — | wall_budget |
| 8 | 0.15 | uniform | G | 32 | 32 | 1.0653e-15 | 0.058039 | 1.2038e-08 | — |
| 8 | 0.44 | uniform | A | 32 | 14.4 | 1.0653e-15 | 0.089785 | — | wall_budget |
| 8 | 0.44 | uniform | A | 32 | 32 | 1.0653e-15 | 0.089882 | 3.2543e-08 | — |
| 8 | 0.44 | uniform | G | 32 | 32 | 1.0653e-15 | 0.076147 | 3.2543e-08 | — |
| 8 | 0.8 | uniform | A | 32 | 17 | 1.0653e-15 | 0.059403 | — | wall_budget |
| 8 | 0.8 | uniform | G | 32 | 32 | 1.0653e-15 | 0.055713 | 2.3081e-08 | — |

## Strict cumulative target

The numerical controller uses no time-doubling trial here. The CP bound applies at the attained time. The path certificate and original force and stored-sign checks were gates in every accepted step.

| Sites | Bond | Rate | Arm | Target | Horizon | Attained | CP upper | Signed error | Rejects | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 4 | 0.44 | A | 0.0001 | 0.1 | 0.010414 | 3.227e-05 | 5.838e-06 | 18 | failed |
| 6 | 4 | 0.44 | G | 0.0001 | 0.1 | 0.010414 | 3.227e-05 | 5.838e-06 | 18 | failed |
| 6 | 4 | 0.44 | A | 0.001 | 0.1 | 0.048438 | 0.00069587 | 0.00011366 | 13 | failed |
| 6 | 4 | 0.44 | G | 0.001 | 0.1 | 0.048438 | 0.00069587 | 0.00011366 | 13 | failed |
| 6 | 4 | 0.44 | A | 0.01 | 0.1 | 0.1 | 0.0031536 | 0.00044219 | 0 | completed |
| 6 | 4 | 0.44 | G | 0.01 | 0.1 | 0.1 | 0.0031536 | 0.00044219 | 0 | completed |
| 6 | 8 | 0.44 | A | 0.0001 | 0.1 | 0.1 | 8.1841e-05 | 8.3619e-06 | 2 | completed |
| 6 | 8 | 0.44 | G | 0.0001 | 0.1 | 0.1 | 8.1841e-05 | 8.3619e-06 | 2 | completed |
| 6 | 8 | 0.44 | A | 0.001 | 0.1 | 0.1 | 0.000514 | 6.2321e-05 | 1 | completed |
| 6 | 8 | 0.44 | G | 0.001 | 0.1 | 0.1 | 0.000514 | 6.2321e-05 | 1 | completed |
| 6 | 8 | 0.44 | A | 0.01 | 0.1 | 0.1 | 0.0012264 | 0.00014808 | 0 | completed |
| 6 | 8 | 0.44 | G | 0.01 | 0.1 | 0.1 | 0.0012264 | 0.00014808 | 0 | completed |
| 8 | 8 | 0.46 | A | 0.0001 | 0.1 | 0.0097643 | 3.1247e-05 | 2.521e-06 | 18 | failed |
| 8 | 8 | 0.46 | G | 0.0001 | 0.1 | 0.0097643 | 3.1247e-05 | 2.521e-06 | 18 | failed |
| 8 | 8 | 0.46 | A | 0.001 | 0.1 | 0.031483 | 0.00056109 | 4.0786e-05 | 17 | failed |
| 8 | 8 | 0.46 | G | 0.001 | 0.1 | 0.031483 | 0.00056109 | 4.0786e-05 | 17 | failed |
| 8 | 8 | 0.46 | A | 0.01 | 0.1 | 0.1 | 0.0054291 | 0.00030809 | 0 | completed |
| 8 | 8 | 0.46 | G | 0.01 | 0.1 | 0.1 | 0.0054291 | 0.00030809 | 0 | completed |
| 16 | 4 | 0.44 | A | 0.0001 | 0.02 | 0.0012219 | 2.4694e-05 | 1.2788e-07 | 16 | failed |
| 16 | 4 | 0.44 | G | 0.0001 | 0.02 | 0.0012219 | 2.4694e-05 | 1.2788e-07 | 16 | failed |
| 16 | 4 | 0.44 | A | 0.001 | 0.02 | 0.0051221 | 0.00050606 | 2.5435e-06 | 16 | failed |
| 16 | 4 | 0.44 | G | 0.001 | 0.02 | 0.0051221 | 0.00050605 | 2.5435e-06 | 16 | failed |
| 16 | 4 | 0.44 | A | 0.01 | 0.02 | 0.02 | 0.0098671 | 4.7025e-05 | 1 | completed |
| 16 | 4 | 0.44 | G | 0.01 | 0.02 | 0.02 | 0.0098671 | 4.7025e-05 | 1 | completed |

## Frozen intrinsic projection-order coupling

At a common *numerical* root, an independently assembled finite odd-space force and restricted matrix determine the exact projected and ambient velocities. The table gives maxima over available common snapshots for each stratum. The intrinsic column is the norm of the post-radial velocity difference. Achieved solver error is the largest native-to-direct absolute velocity discrepancy in either arm at the stated tolerance. The largest observed projected-K condition number, weighted by no statistical model, is a finite-chain diagnostic.

| Sites | Rate | Intrinsic velocity gap | Coupling norm | Condition number | Native error at 1e-7 |
|---|---|---|---|---|---|
| 6 | 0.44 | 2.6944e-16 | 6.5197e-17 | 6.9732 | 1.3519e-08 |
| 8 | 0.15 | 0.018816 | 0.0035192 | 16.659 | 3.4202e-08 |
| 8 | 0.42 | 0.043036 | 0.0075713 | 8.4225 | 2.8831e-08 |
| 8 | 0.44 | 0.062879 | 0.018137 | 12.03 | 3.1127e-08 |
| 8 | 0.46 | 0.041912 | 0.0080225 | 7.1638 | 2.2388e-08 |
| 8 | 0.8 | 0.011377 | 0.002339 | 2.339 | 7.7397e-09 |
| 10 | 0.15 | 0.019285 | 0.0023744 | 18.377 | 3.7883e-08 |
| 10 | 0.42 | 0.047316 | 0.0057164 | 10.255 | 1.8287e-08 |
| 10 | 0.44 | 0.047374 | 0.0057715 | 9.6001 | 2.7376e-08 |
| 10 | 0.46 | 0.047225 | 0.0057781 | 9.007 | 4.447e-08 |
| 10 | 0.8 | 0.014795 | 0.0015626 | 2.7666 | 1.3643e-08 |

Across 2073 matched stored roots, the maximum measured excess over the floating-point signed-root and density certificates was -1.28e-16 and -2.82e-16, respectively. Overlaps and repeated time-zero checkpoints are included. These comparisons test the estimates against an independently propagated finite-ring reference.

Full trajectories, attempts, separate cost accounting and refinement source names can be recovered from the [case table](results/ring_cases.csv), [threshold table](results/ring_thresholds.csv) and [manifest](results/ring_manifest.jsonl).
