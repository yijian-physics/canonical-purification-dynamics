# One-map restarts and correlated errors

These offline probes use fresh high-accuracy inputs at selected steps where both methods have production outputs. They never alter production trajectories or contribute to solver timings. The split case covers all 25 maps. The repeat cases sample weak updates, the first projections and later fixed-state drift. All probes are undriven and use $V=0.5$.

## How to reproduce

Run after the original first-repetition snapshots for `s11c-5`, `r11c`, `r9d` and `r11d` are available. Use the same `STUDY_OUT` and `MULTI_SCRATCH` as for those workers. From the repository root, run

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python3 -m transition_tdvp.multilayer_scaling.restart
```

The [CSV](restart.csv) identifies the trajectory, method, layer, map within that layer and global index $k$. Every production input and output is checked against its worker hash. At each selected map both methods receive a physical MPO exported from the [compact reference](COMPACT.md) immediately before the channel, at tolerance $10^{-10}$. The lift starts a new controller with the original options. S-II-P uses midpoint projection with the production policy and exposure, including 20 at exact half mixing. Grading uses the complete physical spin matrices, including any weight outside the reference sector. Each fresh and production distance is also checked against the compact overlap computation.

Let $R_k$ be the principal root, $C_k$ the fresh output, and $Y_k$ the production output. Define $F_k=C_k-R_k$, $E_k=Y_k-R_k$ and $D_k=Y_k-C_k$. The data use signed Frobenius distances and real Hilbert–Schmidt cosines without rephasing.

| CSV field | Quantity |
|---|---|
| `input_gap` | Direct norm of the fresh export minus the numerical reference before the map |
| `input_radius`, `output_radius` | Reference uncertainty before and after the map, excluding the study's additional $2\times10^{-6}$ guard |
| `input_bond`, `output_bond`, `width` | Maximum bonds of the fresh input and output, and actual fresh lift window width |
| `fresh`, `propagated`, `difference` | Norms of $F_k$, $E_k$, $D_k$ |
| `propagated_before` | Norm of $E_{k-1}$ |
| `cos_difference`, `cos_prior` | Cosines of $F_k$ with $D_k$ and $E_{k-1}$ |
| `cos_layer` | Cosine of $F_k$ with the fresh error for the same site in the preceding layer, when sampled |

The identity $E_k=F_k+D_k$ holds exactly for the measured vectors. The difference includes the effects of inherited state error, history, compression and rank decisions. A fresh lift has no carried memory. None of these differences isolates a linear transport law for errors. Cosines are omitted if either norm is below $2\times10^{-6}$ and should be interpreted cautiously for small norms.

## Why the first update of layer two matters

On the 11-spin weak endpoint split over five layers, $q=0.00200606599868$. An offline wrapper copies the predictor and precompressed input at entry to S-II-P's first correction of the final attempt. It returns the original function's output unchanged. The fields `seed_error`, `seed_local` and `corrected_local` give the predictor's global signed-root error and the relative three-site density residuals before and after correction. Both local residuals use the same precompressed target as the solver. This local check is distinct from a global root error. The CSV records the incoming compression shift and rank, correction count, repeated attempts, rank retries and maximum relative solve residual. The `live_` columns repeat this measurement from the stored production inputs of the split run. The final outputs are checked against the production snapshots in `replay_gap`.

| S-II-P input | Map | Seed global | Seed local | Corrected local | Corrected global |
|---|---:|---:|---:|---:|---:|
| Fresh | 1 | 0.002798 | 0.000463 | 0.0000396 | 0.000118 |
| Fresh | 6 | 0.025987 | 0.005772 | 0.000707 | 0.004051 |
| Production | 6 | 0.026024 | 0.005776 | 0.000708 | 0.004136 |
| Fresh | 10 | 0.025987 | 0.005772 | 0.000715 | 0.004146 |
| Production | 10 | 0.027671 | 0.005786 | 0.000719 | 0.010266 |

At map 6 the production input error was 0.000426 and the incoming trim shift was zero. Even with a fresh input the predictor made a much larger error than on map 1. A single correction reduced the local residual below the solver threshold, leaving 0.405% global error. By map 10 the fresh error was still about 0.415%, while propagation had already crossed 1%. The lift's fresh map-6 error was only 0.0000125, compared with 0.000621 in propagation.

A two-level calculation illustrates why a rank-opening predictor can overshoot. Suppose a flip exchanges two orthogonal pure components. After a first exposure from a pure state the root is $A=\mathrm{diag}(\sqrt{1-q},\sqrt q)$. The small-exposure predictor normalizes $A+\sqrt{q/(1-q)}XAX$. Its second entry is $2\sqrt{q(1-q)}/\sqrt{1+4q(1-q)}$, whereas a second exact exposure gives $\sqrt{2q(1-q)}$. At this split probability the example gives a root error of 0.02593 and relative density residual of 0.00560. This illustrates the effect of already occupied directions. The interacting chain has additional components and the calculation does not establish causation there.

## Repeated error directions

All 25 split restarts meet the guarded 1% threshold for both methods. The following rows give the largest fresh error within each layer, the production error at the end of that layer, and the median of the five same-site cosines against the preceding layer. Errors are percentages of the unit root norm.

| Layer | Lift fresh peak | Lift propagated | Lift cosine | S-II-P fresh peak | S-II-P propagated | S-II-P cosine |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.0469% | 0.0644% | — | 0.0181% | 0.0426% | — |
| 2 | 0.1554% | 0.2952% | −0.0959 | 0.4432% | 1.0266% | 0.4194 |
| 3 | 0.1507% | 0.5899% | 0.9896 | 0.5130% | 1.9591% | 0.9952 |
| 4 | 0.1480% | 0.8788% | 0.9968 | 0.5167% | 2.7920% | 0.9984 |
| 5 | 0.1462% | 1.1635% | 0.9983 | 0.5089% | 3.5101% | 0.9979 |

For layers 3–5 all 15 same-site cosines exceeded 0.989 for lift and 0.994 for S-II-P. The corresponding median cosine of the fresh error with the difference between propagated and fresh outputs was 0.471 and 0.380, respectively. These measurements support coherent accumulation. The errors at different sites need not align. All 25 production S-II-P replays agreed with the stored outputs to zero measured Frobenius distance.

## Repeated original probabilities

| Run and map | Lift fresh | Lift propagated | S-II-P fresh | S-II-P propagated |
|---|---:|---:|---:|---:|
| 11 spins, weak, 8 | 0.699% | 1.189% | 0.140% | 0.258% |
| 11 spins, weak, 18 | 0.687% | 3.871% | 0.117% | 1.023% |
| 9 spins, half mixing, 2 | 23.624% | 23.638% | 0.162% | 0.206% |
| 11 spins, half mixing, 2 | 23.536% | 23.549% | 0.208% | 0.321% |
| 11 spins, half mixing, 6 | <0.000001% | 24.918% | 0.136% | 0.302% |

At half mixing the second channel already produces a large lift error on a fresh input at both sizes. On the 11-spin fixed target at map 6, the large propagated lift error is inherited. The fresh S-II-P error there agrees with the incoming trim shift to numerical precision despite a corrected local residual below $4\times10^{-15}$. Thus a fixed target can still measure effects from numerical compression.

The 76 rows cover 38 paired restarts. The largest fresh input discrepancy against the numerical reference was below $7.63\times10^{-11}$. The separate reference radii remain relevant. These are diagnostic reruns with different input ranks and no cost comparisons.
