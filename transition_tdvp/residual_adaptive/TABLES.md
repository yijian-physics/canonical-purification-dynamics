# Cross-checked comparisons

Errors are guarded maxima. Times are CPU and elapsed seconds per solver run. Parentheses in timing columns enclose the observed range around the median. Peak memory is in MiB. All timed comparisons exclude preparation and grading. A prefix after an accuracy failure is diagnostic only.

## First 75 sweeps

Every run starts at the prepared input. Both baths have 300 elementary maps and 74 kicks. Earlier methods here are fresh attempts with the same resource ceiling.

| V | p | Method | Earlier outcome | New peak | Full passes | CPU s | Wall s | RSS |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 0.0 | 7.5e-06 | Lift | miss 221 (1.4926%) | 0.0732% | 3/3 | 144 (142.1–144.4) | 214.3 (211.6–239.3) | 168.5 (166.6–181.1) |
| 0.0 | 7.5e-06 | S-II-P | miss 228 (1.4340%) | 0.1425% | 3/3 | 75.97 (70.81–76.14) | 107.9 (80.5–118.7) | 147.2 (146.8–158.6) |
| 0.5 | 7.5e-06 | Lift | miss 162 (1.5447%) | 0.0719% | 3/3 | 260.1 (254.1–261.4) | 384.9 (379.4–388.1) | 187.6 (153.2–201.2) |
| 0.5 | 7.5e-06 | S-II-P | unsafe numerical endpoint after 55 | 0.1162% | 3/3 | 79.61 (77.37–81.09) | 114.9 (114.8–129.4) | 160.7 (150.1–181.1) |
| 0.0 | 0.5 | Lift | miss 2 (58.0096%) | 0.0201% | 3/3 | 64.01 (62.28–67.91) | 95.5 (71.49–98.66) | 144 (141–178.5) |
| 0.0 | 0.5 | S-II-P | 0.5010% | 0.0156% | 3/3 | 56.13 (54.52–57.34) | 91.04 (78.44–94.13) | 124.4 (119.2–159.1) |
| 0.5 | 0.5 | Lift | miss 2 (30.2709%) | 0.0520% | 3/3 | 222.4 (213.7–222.4) | 326.3 (321.7–327.8) | 167.7 (143.2–171.6) |
| 0.5 | 0.5 | S-II-P | 0.2881% | 0.0343% | 3/3 | 147.5 (145.2–147.9) | 216.6 (215.9–238.2) | 153.7 (126.4–158.4) |

## Bath response and work

The ratio uses the raw endpoint error divided by the omission distance. Z errors are Euclidean distances across sites. Counts refer to bath events, including accepted width across multiple iterations. A carry returns the unchanged state and advances the residual. Rejected proposals can also yield identity updates.

| V | p | Method | Omit | Final upper | Ratio | Z signal | Z error | Z vs omission | Carries | Width | Whole | Max layers | Peak center bond |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 7.5e-06 | Lift | 1.5247% | 0.0388% | 0.02528 | 0.0003844 | 5.807e-06 | 0.0003798 | 177 | 7 | 0 | 2 | 107 |
| 0.0 | 7.5e-06 | S-II-P | 1.5247% | 0.0461% | 0.03007 | 0.0003844 | 6.451e-06 | 0.0003781 | 263 | 0 | 0 | 0 | 113 |
| 0.5 | 7.5e-06 | Lift | 1.3294% | 0.0413% | 0.03093 | 0.0001412 | 2.318e-05 | 0.0001392 | 18 | 7 | 0 | 2 | 256 |
| 0.5 | 7.5e-06 | S-II-P | 1.3294% | 0.0653% | 0.04893 | 0.0001412 | 4.577e-06 | 0.0001372 | 264 | 0 | 0 | 0 | 256 |
| 0.0 | 0.5 | Lift | 109.3049% | 0.0161% | 0.0001455 | 0.2267 | 6.056e-06 | 0.2267 | 291 | 9 | 5 | 7 | 93 |
| 0.0 | 0.5 | S-II-P | 109.3049% | 0.0156% | 0.0001403 | 0.2267 | 2.654e-06 | 0.2267 | 292 | 0 | 0 | 0 | 23 |
| 0.5 | 0.5 | Lift | 107.4050% | 0.0406% | 0.0003759 | 0.06781 | 7.746e-06 | 0.06781 | 179 | 9 | 24 | 8 | 116 |
| 0.5 | 0.5 | S-II-P | 107.4050% | 0.0295% | 0.0002722 | 0.06781 | 1.944e-06 | 0.06781 | 218 | 0 | 0 | 0 | 113 |

## Five-sweep trials

Each cell shows the first trial. Budget and storage indicate a stopped trajectory. Per-event results, subsequent repetitions and all timing ranges are in [results.csv](data/results.csv) and [timings.csv](data/timings.csv). The last column gives a separate 1,200-second allowance where available.

| N | V | p | Baths | Lift | CPU s | S-II-P | CPU s | Longer attempt |
|---:|---:|---:|---:|---|---:|---|---:|---|
| 9 | 0.0 | 2e-06 | 20 | 0.0597% | 2.612 | 0.0597% | 2.855 |  |
| 9 | 0.5 | 2e-06 | 20 | 0.0545% | 2.674 | 0.0545% | 2.788 |  |
| 9 | 0.0 | 0.5 | 20 | 0.0620% | 26.08 | 0.0213% | 18.12 |  |
| 9 | 0.5 | 0.5 | 20 | 0.0583% | 43.56 | 0.0247% | 23.93 |  |
| 11 | 0.0 | 2e-06 | 25 | 0.0742% | 0.04935 | 0.0716% | 1.792 |  |
| 11 | 0.5 | 2e-06 | 25 | 0.5070% | 0.7492 | budget after 24 | 310.6 | 0.7225% |
| 11 | 0.0 | 0.5 | 25 | storage after 21, miss 2 | 2.413 | 0.4998% | 1.055 |  |
| 11 | 0.5 | 0.5 | 25 | storage after 8, miss 2 | 2.749 | 0.4572% | 62.41 |  |
| 13 | 0.0 | 2e-06 | 30 | 0.0743% | 0.06444 | 0.0717% | 2.489 |  |
| 13 | 0.5 | 2e-06 | 30 | 0.5637% | 1.118 | budget after 22 | 130.9 |  |
| 13 | 0.0 | 0.5 | 30 | storage after 18, miss 2 | 3.223 | 0.4994% | 1.779 |  |
| 13 | 0.5 | 0.5 | 30 | storage after 4, miss 2 | 6.513 | budget after 25 | 117.5 |  |
| 19 | 0.0 | 2e-06 | 45 | 0.0745% | 0.1155 | 0.0717% | 5.99 |  |
| 19 | 0.0 | 0.5 | 45 | storage after 24, miss 2 | 8.453 | 0.5002% | 3.18 |  |
| 31 | 0.0 | 2e-06 | 75 | 0.0750% | 0.1561 | 0.0718% | 10.67 |  |
| 31 | 0.0 | 0.5 | 75 | storage after 36, miss 2 | 12.13 | 0.4961% | 9.073 |  |
| 47 | 0.0 | 2e-06 | 115 | 0.0756% | 0.2348 | 0.0718% | 23.54 |  |
| 47 | 0.0 | 0.5 | 115 | storage after 52, miss 2 | 18.42 | 0.5027% | 23.06 |  |
| 63 | 0.0 | 2e-06 | 155 | 0.0762% | 0.3166 | 0.0718% | 37.32 |  |
| 63 | 0.0 | 0.5 | 155 | storage after 68, miss 2 | 19.4 | budget after 17, miss 11 | 175.4 |  |

## Controls and extensions

A split endpoint job returns only 24 physical boundaries. All other split jobs owe 324 outputs. Refinements count retained fine solutions out of all retried physical events. Errors and times refer to trial one.

| Case | D | Method | Policy | Outputs | Status | First miss | Peak | CPU s | RSS | Refinements |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| 9buniform | 100 | lift | full | 499 | pass |  | 0.0667% | 196.4 | 147.9 | 0/0 |
| 9buniform | 100 | siip | full | 499 | pass |  | 0.1033% | 107.3 | 163 | 0/0 |
| 9bzero | 5 | lift | full | 24 | pass |  | 0.0002% | 2.664 | 136 | 0/0 |
| 9bzero | 5 | siip | full | 24 | pass |  | 0.0002% | 2.955 | 145.3 | 0/0 |
| 9bforty | 5 | lift | full | 24 | pass |  | 0.0430% | 77.69 | 146.5 | 7/8 |
| 9bforty | 5 | siip | full | 24 | pass |  | 0.0197% | 62.62 | 141.6 | 4/8 |
| 9bmerged | 5 | lift | full | 24 | pass |  | 0.6042% | 24.81 | 160.6 | 0/0 |
| 9bmerged | 5 | siip | full | 24 | pass |  | 0.6768% | 20.69 | 150 | 0/0 |
| 9bsplit | 5 | lift | full | 324 | pass |  | 0.6645% | 296.2 | 139.1 | 0/1 |
| 9bsplit | 5 | lift | raw | 324 | pass |  | 0.3145% | 178.4 | 151.2 | 0/0 |
| 9bsplit | 5 | lift | end | 24 | endpoint pass |  | 0.6193% | 28.56 | 160.1 | 0/0 |
| 9bsplit | 5 | lift | group | 324 | pass |  | 0.6645% | 225.8 | 162.5 | 0/0 |
| 9bsplit | 5 | siip | full | 324 | pass |  | 0.6845% | 242.4 | 150.9 | 0/8 |
| 9bsplit | 5 | siip | raw | 324 | pass |  | 0.6616% | 79.27 | 130 | 0/0 |
| 9bsplit | 5 | siip | end | 24 | endpoint pass |  | 0.6762% | 26.63 | 134.3 | 0/1 |
| 9bsplit | 5 | siip | group | 324 | pass |  | 0.7042% | 179.1 | 133.1 | 0/0 |
| 9duniform | 100 | lift | full | 499 | pass |  | 0.0492% | 368.9 | 214.5 | 0/0 |
| 9duniform | 100 | siip | full | 499 | pass |  | 0.0861% | 114.3 | 193.9 | 0/0 |
| 9dzero | 5 | lift | full | 24 | pass |  | 0.0372% | 2.73 | 125.6 | 0/0 |
| 9dzero | 5 | siip | full | 24 | pass |  | 0.0372% | 2.777 | 143.7 | 0/0 |
| 9dforty | 5 | lift | full | 24 | pass |  | 0.0421% | 87.04 | 170.2 | 7/7 |
| 9dforty | 5 | siip | full | 24 | pass |  | 0.0322% | 63.31 | 140.2 | 7/7 |
| 9dmerged | 5 | lift | full | 24 | pass |  | 0.1040% | 23.72 | 163.2 | 0/0 |
| 9dmerged | 5 | siip | full | 24 | pass |  | 0.0409% | 22.75 | 144.5 | 0/0 |
| 9dsplit | 5 | lift | full | 324 | pass |  | 0.2433% | 348.3 | 177.2 | 0/0 |
| 9dsplit | 5 | lift | raw | 324 | pass |  | 0.1583% | 236.7 | 166.3 | 0/0 |
| 9dsplit | 5 | lift | end | 24 | endpoint pass |  | 0.1036% | 29.48 | 154.4 | 0/0 |
| 9dsplit | 5 | lift | group | 324 | pass |  | 0.4037% | 265.3 | 181.2 | 0/0 |
| 9dsplit | 5 | siip | full | 324 | pass |  | 0.3156% | 223.3 | 156.3 | 0/0 |
| 9dsplit | 5 | siip | raw | 324 | pass |  | 0.2908% | 69.46 | 177.4 | 0/0 |
| 9dsplit | 5 | siip | end | 24 | endpoint pass |  | 0.0267% | 27.77 | 172.3 | 0/0 |
| 9dsplit | 5 | siip | group | 324 | pass |  | 0.4562% | 169.9 | 169.2 | 0/0 |
| transfer | 3 | lift | full | 11 | pass |  | 0.0411% | 0.391 | 73.59 | 0/0 |
| transfer | 3 | siip | full | 11 | pass |  | 0.0188% | 0.3311 | 74.62 | 0/0 |

## Interacting ablations

A split endpoint job returns only 24 physical boundaries. All other split jobs owe 324 outputs. Refinements count retained fine solutions out of all retried physical events. Errors and times refer to trial one.

| Case | D | Method | Policy | Outputs | Status | First miss | Peak | CPU s | RSS | Refinements |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|
| 9duniform | 75 | lift | full | 374 | pass |  | 0.0719% | 254.1 | 153.2 | 0/0 |
| 9duniform | 75 | lift | memoryless | 374 | miss | 303 | 1.2598% | 264.6 | 190.9 | 0/0 |
| 9duniform | 75 | lift | tight | 374 | pass |  | 0.7866% | 314.3 | 184.9 | 0/0 |
| 9duniform | 75 | lift | single | 374 | pass |  | 0.0719% | 254.1 | 207.3 | 0/0 |
| 9duniform | 75 | lift | six | 374 | pass |  | 0.4387% | 350.4 | 188.1 | 0/54 |
| 9duniform | 75 | lift | local | 374 | pass |  | 0.0719% | 257.7 | 222.3 | 0/0 |
| 9duniform | 75 | siip | full | 374 | pass |  | 0.1162% | 81.09 | 150.1 | 0/0 |
| 9duniform | 75 | siip | memoryless | 374 | pass |  | 0.1070% | 242.1 | 194.6 | 0/0 |
| 9duniform | 75 | siip | tight | 374 | pass |  | 0.0263% | 269.5 | 174.7 | 0/0 |
| 9duniform | 75 | siip | single | 374 | pass |  | 0.1162% | 62.1 | 193 | 0/0 |
| 9dhalf | 5 | lift | full | 24 | pass |  | 0.0583% | 43.56 | 132.2 | 0/0 |
| 9dhalf | 5 | lift | memoryless | 24 | pass |  | 0.0978% | 43.38 | 180.5 | 0/0 |
| 9dhalf | 5 | lift | tight | 24 | pass |  | 0.0246% | 47.65 | 181.9 | 0/0 |
| 9dhalf | 5 | lift | single | 24 | miss | 1 | 16.9073% | 17.62 | 192.1 | 0/0 |
| 9dhalf | 5 | lift | six | 24 | miss | 2 | 29.2648% | 33.02 | 210 | 0/0 |
| 9dhalf | 5 | lift | local | 24 | miss | 17 | 11.4987% | 39.06 | 187.8 | 0/0 |
| 9dhalf | 5 | siip | full | 24 | pass |  | 0.0247% | 23.93 | 139.3 | 0/0 |
| 9dhalf | 5 | siip | memoryless | 24 | pass |  | 0.0407% | 27.82 | 179.3 | 0/0 |
| 9dhalf | 5 | siip | tight | 24 | pass |  | 0.0103% | 29.55 | 173.2 | 0/0 |
| 9dhalf | 5 | siip | single | 24 | miss | 1 | 18.0969% | 11.96 | 178.9 | 0/0 |
| 9dweak | 5 | lift | full | 24 | pass |  | 0.0545% | 2.674 | 151.7 | 0/0 |
| 9dweak | 5 | lift | memoryless | 24 | pass |  | 0.0751% | 14.4 | 177.6 | 0/0 |
| 9dweak | 5 | lift | tight | 24 | pass |  | 0.0384% | 14.98 | 188.4 | 0/0 |
| 9dweak | 5 | lift | single | 24 | pass |  | 0.0545% | 2.418 | 156 | 0/0 |
| 9dweak | 5 | lift | six | 24 | pass |  | 0.0545% | 2.468 | 156.8 | 0/0 |
| 9dweak | 5 | lift | local | 24 | pass |  | 0.0545% | 2.455 | 153.7 | 0/0 |
| 9dweak | 5 | siip | full | 24 | pass |  | 0.0545% | 2.788 | 155 | 0/0 |
| 9dweak | 5 | siip | memoryless | 24 | pass |  | 0.0665% | 13.46 | 165.1 | 0/0 |
| 9dweak | 5 | siip | tight | 24 | pass |  | 0.0174% | 14.29 | 177.1 | 0/0 |
| 9dweak | 5 | siip | single | 24 | pass |  | 0.0545% | 2.128 | 152.2 | 0/0 |
